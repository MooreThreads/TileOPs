"""MUSA paged GQA prefill: gather the pages once, then scan packed KV panels.

The slab path runs two launches per sixteen query rows and materializes a score slab per
slab of queries, which is quadratic in the query length: llama-8b's 8k-key prefill spent
2.2 s against a 18 ms reference. This path gathers the live cache rows into one packed
THD buffer -- the KV pages are read once, in the layout the attention kernel wants -- and
then runs a flash scan whose launch covers the whole query range.

The gather reads only the live rows and zero-pads when the grouped scan needs a full
trailing panel. Its traffic follows sequence lengths, not page table capacity. Its grid comes from the packed
buffer's own extent, which is why the row count is read back once per call: a page table
can reserve far more rows than a request uses (2048 pages of 64 for 4k keys), and sizing
the launch by the reservation is what cost llama-8b-serving-step 497 ms.
"""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.online_softmax import (
    make_apply_softcap,
    make_online_softmax_with_mask_guard,
    make_rescale,
    make_sink_scale,
)
from tileops._kernels.attention.varlen_rope import rope_channel_pair
from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops.musa.kernels.attention.gqa_paged_packed import prefix
from tileops.musa.kernels.attention.gqa_paged_packed_tme import (
    packed_wide_scan,
    packed_wide_schedule,
)
from tileops.musa.kernels.attention.gqa_prefill_varlen import _gqa_prefill_varlen_fwd_kernel

_CACHE_DTYPES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
}

ROWS_PER_CTA = 32
SCAN_M, SCAN_N, SCAN_STAGES = 64, 64, 2


@functools.lru_cache(maxsize=64)
def _grouped_scan(
    batch,
    heads,
    heads_kv,
    dim,
    dtype,
    causal,
    left,
    right,
    score_scale,
    softcap,
    rotary_dim,
    positions,
    rope_layout,
    table_dtype,
    has_sinks,
):
    """Hold a KV group's query rows together and pipeline full packed KV panels."""
    block_m, block_n = SCAN_M, SCAN_N
    group = heads // heads_kv
    accum_dtype = "float32"
    softmax_scale = LOG2E * score_scale if score_scale > 0 and not softcap else LOG2E
    online_softmax = make_online_softmax_with_mask_guard(
        softmax_scale, accum_dtype, block_m, block_n
    )
    apply_softcap = (
        make_apply_softcap(score_scale, softcap, accum_dtype, block_m, block_n) if softcap else None
    )
    rescale = make_rescale(block_m, dim)
    tiling = GroupTiling(batch, block_m, rows_per_offset=group)
    sink_scale = make_sink_scale(softmax_scale, accum_dtype, block_m, head_group=group)

    @tilelang.jit(
        out_idx=[-1],
        target="musa",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        total_q = T.dynamic("total_q")
        total_kv = T.dynamic("total_kv")
        q_shape = (total_q, heads, dim)
        kv_shape = (total_kv, heads_kv, dim)
        rope_shape = (positions, max(1, rotary_dim // 2))

        @T.prim_func
        def main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            cu: T.Tensor((batch + 1,), "int32"),
            offsets: T.Tensor((batch + 1,), "int32"),
            lengths: T.Tensor((batch,), "int32"),
            cos: T.Tensor(rope_shape, table_dtype),
            sin: T.Tensor(rope_shape, table_dtype),
            sinks: T.Tensor((heads,), "float32"),
            out: T.Tensor(q_shape, dtype),
        ):
            with T.Kernel(tiling.tile_upper_bound(total_q * group), heads_kv, threads=128) as (
                tile,
                kv_head,
            ):
                q_shared = T.alloc_shared((block_m, dim), dtype)
                k_shared = T.alloc_shared((block_n, dim), dtype)
                v_shared = T.alloc_shared((block_n, dim), dtype)
                score = T.alloc_fragment((block_m, block_n), accum_dtype)
                prob = T.alloc_shared((block_m, block_n), dtype)
                acc = T.alloc_fragment((block_m, dim), accum_dtype)
                peak = T.alloc_fragment((block_m,), accum_dtype)
                old_peak = T.alloc_fragment((block_m,), accum_dtype)
                factor = T.alloc_fragment((block_m,), accum_dtype)
                panel_sum = T.alloc_fragment((block_m,), accum_dtype)
                denom = T.alloc_fragment((block_m,), accum_dtype)
                inv_denom = T.alloc_fragment((block_m,), accum_dtype)
                tile_cum = T.alloc_shared((batch + 1,), "int32")
                lo = T.alloc_local((1,), "int32")
                hi = T.alloc_local((1,), "int32")
                owner = T.alloc_local((1,), "int32")
                first_row = T.alloc_local((1,), "int32")

                tiling.cumsum_offsets(cu, tile_cum)
                if tile < tile_cum[batch]:
                    tiling.decode(tile, tile_cum, lo, hi, owner, first_row)
                    request = owner[0]
                    row0 = first_row[0]
                    q_start = cu[request]
                    q_len = cu[request + 1] - q_start
                    kv_start = offsets[request]
                    kv_len = lengths[request]
                    rows = q_len * group
                    align = kv_len - q_len
                    if rotary_dim:
                        for row, freq in T.Parallel(block_m, rotary_dim // 2):
                            index = T.min(row0 + row, rows - 1)
                            pos = index // group + align
                            head = kv_head * group + index % group
                            first, second = rope_channel_pair(rope_layout, rotary_dim // 2, freq)
                            even = T.cast(q[q_start + index // group, head, first], accum_dtype)
                            odd = T.cast(q[q_start + index // group, head, second], accum_dtype)
                            cosine = T.cast(cos[pos, freq], accum_dtype)
                            sine = T.cast(sin[pos, freq], accum_dtype)
                            q_shared[row, first] = even * cosine - odd * sine
                            q_shared[row, second] = odd * cosine + even * sine
                    if rotary_dim < dim:
                        for row, channel in T.Parallel(block_m, dim - rotary_dim):
                            index = T.min(row0 + row, rows - 1)
                            head = kv_head * group + index % group
                            q_shared[row, rotary_dim + channel] = q[
                                q_start + index // group, head, rotary_dim + channel
                            ]
                    T.clear(acc)
                    T.clear(denom)
                    T.fill(peak, -T.infinity(accum_dtype))

                    last_q = T.min(row0 + block_m - 1, rows - 1) // group + align
                    if causal:
                        end = T.min(kv_len, last_q + 1)
                    elif right >= 0:
                        end = T.min(kv_len, last_q + 1 + right)
                    else:
                        end = kv_len
                    begin = T.max(0, row0 // group + align - left) // block_n if left >= 0 else 0
                    panels = T.max(0, T.ceildiv(end, block_n) - begin)

                    for panel in T.Pipelined(panels, num_stages=SCAN_STAGES):
                        key0 = (begin + panel) * block_n
                        start = kv_start + key0
                        T.copy(k[start : start + block_n, kv_head, :], k_shared)
                        T.copy(v[start : start + block_n, kv_head, :], v_shared)
                        T.gemm(
                            q_shared,
                            k_shared,
                            score,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            clear_accum=True,
                        )
                        if softcap:
                            apply_softcap(score)
                        elif score_scale <= 0:
                            for row, col in T.Parallel(block_m, block_n):
                                score[row, col] *= score_scale
                        for row, col in T.Parallel(block_m, block_n):
                            pos = (row0 + row) // group + align
                            key_pos = key0 + col
                            masked = (row0 + row >= rows) | (key_pos >= kv_len)
                            if causal:
                                masked = masked | (key_pos > pos)
                            elif right >= 0:
                                masked = masked | (key_pos > pos + right)
                            if left >= 0:
                                masked = masked | (key_pos < pos - left)
                            if masked:
                                score[row, col] = -T.infinity(accum_dtype)
                        online_softmax(score, peak, old_peak, factor, panel_sum, denom)
                        T.copy(score, prob)
                        rescale(acc, factor)
                        T.gemm(prob, v_shared, acc, policy=T.GemmWarpPolicy.FullRow)
                    for row in T.Parallel(block_m):
                        inv_denom[row] = T.if_then_else(denom[row] > 0, 1.0 / denom[row], 0)
                    if has_sinks:
                        sink_scale(peak, denom, sinks, kv_head * group, inv_denom, row0)
                    for row, channel in T.Parallel(block_m, dim):
                        if row0 + row < rows:
                            token = q_start + (row0 + row) // group
                            head = kv_head * group + (row0 + row) % group
                            out[token, head, channel] = acc[row, channel] * inv_denom[row]

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _dequant_q(batch, heads, heads_kv, dim, dtype, request_scales):
    """Dequantize an FP8 packed query, leaving the rotation to the attention kernel."""
    total_q = T.dynamic("total_q")
    groups = heads // heads_kv

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, dim), "float8_e4m3fn"),
            cu: T.Tensor((batch + 1,), "int32"),
            q_scale: T.Tensor((batch * heads_kv if request_scales else 1,), "float32"),
            out: T.Tensor((total_q, heads, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(total_q * heads * dim, 256), threads=128) as block:
                for lane in T.Parallel(256):
                    linear = block * 256 + lane
                    if linear < total_q * heads * dim:
                        row = linear // (heads * dim)
                        head = linear // dim % heads
                        channel = linear % dim
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (row >= cu[candidate]) & (row < cu[candidate + 1]):
                                request = candidate
                        index = request * heads_kv + head // groups if request_scales else 0
                        out[row, head, channel] = T.cast(
                            T.cast(q[row, head, channel], "float32") * q_scale[index], dtype
                        )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _gather(
    batch,
    width,
    heads_kv,
    dim,
    dtype,
    cache_dtype,
    page_size,
    rotary_dim,
    positions,
    layout,
    request_scales,
    table_dtype,
    pad=False,
):
    """Pack the live rows of a paged cache into THD, rotating keys and dequantizing FP8."""
    half = max(rotary_dim // 2, 1)
    pool_rows = T.dynamic("pool_rows")
    total = T.dynamic("total")
    elements = heads_kv * dim

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            k: T.Tensor((pool_rows, heads_kv, dim), cache_dtype),
            v: T.Tensor((pool_rows, heads_kv, dim), cache_dtype),
            lengths: T.Tensor((batch,), "int32"),
            table: T.Tensor((batch, width), "int32"),
            offsets: T.Tensor((batch + 1,), "int32"),
            cos: T.Tensor((positions, half), table_dtype),
            sin: T.Tensor((positions, half), table_dtype),
            k_scale: T.Tensor((batch * heads_kv if request_scales else 1,), "float32"),
            v_scale: T.Tensor((batch * heads_kv if request_scales else 1,), "float32"),
            packed_k: T.Tensor((total, heads_kv, dim), dtype),
            packed_v: T.Tensor((total, heads_kv, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(total * elements, 256), threads=128) as block:
                for lane in T.Parallel(256):
                    linear = block * 256 + lane
                    if linear < total * elements:
                        row = linear // elements
                        head = linear // dim % heads_kv
                        channel = linear % dim
                        # A packed row belongs to the request whose range holds it.
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (row >= offsets[candidate]) & (row < offsets[candidate + 1]):
                                request = candidate
                        position = row - offsets[request]
                        if not pad or position < lengths[request]:
                            physical = (
                                table[request, position // page_size] * page_size
                                + position % page_size
                            )
                            # A scalar pair of scales is one element; a per-request one is
                            # indexed by (request, KV head) like the packed gather does.
                            index = request * heads_kv + head if request_scales else 0
                            key = T.alloc_var(
                                "float32", T.cast(k[physical, head, channel], "float32")
                            )
                            if rotary_dim > 0 and channel < rotary_dim:
                                # A ternary *index* is rejected by this backend ("variables
                                # (lane,) are used"); selecting between two direct loads is not.
                                if layout == "neox":
                                    frequency = channel % half
                                    first = channel < half
                                    other = T.if_then_else(
                                        first,
                                        T.cast(k[physical, head, channel + half], "float32"),
                                        T.cast(k[physical, head, channel - half], "float32"),
                                    )
                                else:
                                    frequency = channel // 2
                                    first = channel % 2 == 0
                                    other = T.if_then_else(
                                        first,
                                        T.cast(k[physical, head, channel + 1], "float32"),
                                        T.cast(k[physical, head, channel - 1], "float32"),
                                    )
                                sine = T.cast(sin[position, frequency], "float32")
                                key = key * T.cast(
                                    cos[position, frequency], "float32"
                                ) + T.if_then_else(first, -other * sine, other * sine)
                            # The rotation is linear, so scaling the rotated key is the same as
                            # rotating a scaled one and keeps the FP8 epilogue in one place.
                            value = T.alloc_var(
                                "float32", T.cast(v[physical, head, channel], "float32")
                            )
                            if cache_dtype != dtype:
                                key = key * k_scale[index]
                                value = value * v_scale[index]
                            packed_k[row, head, channel] = T.cast(key, dtype)
                            packed_v[row, head, channel] = T.cast(value, dtype)
                        else:
                            packed_k[row, head, channel] = T.cast(0, dtype)
                            packed_v[row, head, channel] = T.cast(0, dtype)

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _cast(src, dst):
    """Move a packed tensor between the call's dtype and the FP16 it computes in."""

    @tilelang.jit(out_idx=[1])
    def build():
        total = T.dynamic("total")

        @T.prim_func
        def main(x: T.Tensor((total,), src), out: T.Tensor((total,), dst)):
            with T.Kernel(T.ceildiv(total, 1024), threads=256) as block:
                for lane in T.Parallel(1024):
                    index = block * 1024 + lane
                    if index < total:
                        out[index] = T.cast(x[index], dst)

        return main

    return build()


def forward(
    call,
    q,
    k,
    v,
    lengths,
    table,
    cu,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    rope_cos=None,
    rope_sin=None,
    sinks=None,
):
    """Run a paged prefill call through the gather and the packed flash kernel."""
    batch, width = table.shape
    cache_is_fp8 = k.dtype == torch.float8_e4m3fn
    if q.dtype == torch.float8_e4m3fn:
        if q_scale is None:
            raise ValueError("an FP8 query needs its scale")
    elif q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != call.dtype:
        raise ValueError("requires 16-bit queries matching the output")
    if k.dtype != v.dtype or k.dtype not in _CACHE_DTYPES:
        raise ValueError("requires matching 16-bit or FP8 caches")
    if lengths.dtype != torch.int32 or table.dtype != torch.int32 or cu.dtype != torch.int32:
        raise ValueError("only int32 metadata supported")
    if not all(tensor.is_contiguous() for tensor in (q, k, v, lengths, table, cu)):
        raise ValueError("requires contiguous operands")
    if not cache_is_fp8 and (k_scale is not None or v_scale is not None):
        raise ValueError("a 16-bit cache takes no scale")
    if k_scale is None:
        k_scale = torch.ones((1,), device=q.device, dtype=torch.float32)
    if v_scale is None:
        v_scale = torch.ones((1,), device=q.device, dtype=torch.float32)
    if k_scale.numel() != v_scale.numel() or k_scale.numel() not in (1, batch * call.heads_kv):
        raise ValueError("invalid per-request/head scale count")
    request_scales = k_scale.numel() != 1
    k_scale = k_scale.contiguous().view(-1)
    v_scale = v_scale.contiguous().view(-1)

    dtype = "float16" if call.dtype == torch.float16 else "bfloat16"
    q_is_fp8 = q.dtype == torch.float8_e4m3fn
    # An FP8 operand carries three mantissa bits into a 16-bit tile, and rounding the
    # dequantized query and cache to bf16's eight then moves a logit by enough to shift a
    # broad softmax: llama-8b-fp8-prefill lands 0.134 off against a 0.125 budget in bf16
    # and inside it in fp16, whose eleven bits keep the dequantized values.
    compute = "float16" if (q_is_fp8 or cache_is_fp8) and call.dtype == torch.bfloat16 else dtype
    compute_type = torch.float16 if compute == "float16" else torch.bfloat16
    rotary_dim = call.rotary_dim if call.fuse_rope else 0
    positions = call.max_position if call.fuse_rope else 1
    if rope_cos is None:
        rope_cos = torch.empty((1, 1), dtype=compute_type, device=q.device)
        rope_sin = torch.empty_like(rope_cos)
    if sinks is None:
        sinks = torch.empty((call.heads,), dtype=torch.float32, device=q.device)

    if q_is_fp8:
        dequantized = torch.empty(
            (q.shape[0], call.heads, call.dim), dtype=compute_type, device=q.device
        )
        _dequant_q(batch, call.heads, call.heads_kv, call.dim, compute, q_scale.numel() != 1)(
            q, cu, q_scale.contiguous().view(-1), dequantized
        )
        q = dequantized
    elif q.dtype != compute_type:
        q = _cast("bfloat16", compute)(q.view(-1)).view(q.shape)
    shared = ((SCAN_M + 2 * SCAN_STAGES * SCAN_N) * call.dim + SCAN_M * SCAN_N) * q.element_size()
    grouped = (
        call.heads > call.heads_kv
        and q.shape[0] * call.heads // SCAN_M >= call.sm_count
        and call.dim % 32 == 0
        and shared + 4 * (batch + 1) + 4096 <= call.smem_budget
    )
    offsets = torch.empty((batch + 1,), dtype=torch.int32, device=q.device)
    prefix(batch, SCAN_N if grouped else 1)(lengths, offsets)
    total = int(offsets[-1].item())
    packed_k = torch.empty((total, call.heads_kv, call.dim), dtype=compute_type, device=q.device)
    packed_v = torch.empty_like(packed_k)
    table_dtype = "float16" if rope_cos.dtype == torch.float16 else "bfloat16"
    _gather(
        batch,
        width,
        call.heads_kv,
        call.dim,
        compute,
        _CACHE_DTYPES[k.dtype],
        call.page_size,
        rotary_dim,
        positions,
        call.rope_layout,
        request_scales,
        table_dtype,
        grouped,
    )(k, v, lengths, table, offsets, rope_cos, rope_sin, k_scale, v_scale, packed_k, packed_v)

    scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
    schedule = (
        packed_wide_schedule(call, q, batch, scale, cache_is_fp8)
        if grouped and not q_is_fp8
        else None
    )
    if schedule is not None:
        attention = packed_wide_scan(
            batch,
            q.shape[0],
            call.heads_kv,
            call.heads // call.heads_kv,
            call.dim,
            call.is_causal,
            call.window_size_left,
            call.window_size_right,
            scale,
            compute,
            *schedule,
        )
        out = attention(q, packed_k, packed_v, lengths, offsets, cu)
    elif grouped:
        attention = _grouped_scan(
            batch,
            call.heads,
            call.heads_kv,
            call.dim,
            compute,
            call.is_causal,
            call.window_size_left,
            call.window_size_right,
            call.dim**-0.5 if call.sm_scale is None else call.sm_scale,
            call.softcap or 0.0,
            rotary_dim,
            positions,
            call.rope_layout,
            table_dtype,
            call.has_sinks,
        )
        out = attention(q, packed_k, packed_v, cu, offsets, lengths, rope_cos, rope_sin, sinks)
    else:
        attention = _gqa_prefill_varlen_fwd_kernel(
            batch,
            call.heads,
            call.heads_kv,
            call.dim,
            call.is_causal,
            call.sm_scale,
            call.softcap or 0.0,
            compute,
            call.window_size_left,
            call.window_size_right,
            call.fuse_rope,
            positions,
            rotary_dim,
            call.rope_layout,
            table_dtype,
            call.has_sinks,
        )(32, 64, 1, 128)
        if call.fuse_rope:
            out = attention(q, packed_k, packed_v, cu, offsets, rope_cos, rope_sin, sinks)
        else:
            out = attention(q, packed_k, packed_v, cu, offsets, sinks)
    if compute == dtype:
        return out
    return _cast(compute, dtype)(out.view(-1)).view(out.shape)
