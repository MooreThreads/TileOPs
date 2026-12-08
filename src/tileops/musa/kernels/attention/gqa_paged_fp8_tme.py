"""Direct paged E4M3 QK/PV on MP31, with FP32 online softmax and BF16 output."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops.musa.kernels.attention.gqa_paged_fp8_overlap import fp8_scan as overlap_scan

_BLOCK_N = 64
_TME_ROW_BYTES = 128
_PROBABILITY_FACTOR = 256.0


def _score_scale(call):
    return (call.sm_scale if call.sm_scale is not None else call.dim**-0.5) * LOG2E


def fp8_plan(call, q, key, value, lengths, table, cu, scales):
    """Return a tile size when descriptors and operands meet the FP8 TME contract."""
    if (
        call.arch != 31
        or call.dtype != torch.bfloat16
        or not q.dtype == key.dtype == value.dtype == torch.float8_e4m3fn
        or call.fuse_rope
        or call.has_sinks
        or call.softcap
        or call.return_lse
        or call.uses_sliding_window
        or not call.whole_head_groups
        or call.heads == 0
        or not 0 < call.dim <= 2 * _TME_ROW_BYTES
        or call.dim * key.element_size() % _TME_ROW_BYTES
        or call.page_size < _BLOCK_N
        or call.page_size % _BLOCK_N
        or not lengths.dtype == table.dtype == cu.dtype == torch.int32
        or not all(tensor.is_contiguous() for tensor in (q, key, value, lengths, table, cu))
        or q.data_ptr() % 16
        or key.data_ptr() % _TME_ROW_BYTES
        or value.data_ptr() % _TME_ROW_BYTES
        or not 0 < _score_scale(call) <= torch.finfo(torch.float32).max
    ):
        return 0

    batch, pages = table.shape
    if not (batch and pages and q.numel() and key.numel()) or key.shape != value.shape:
        return 0
    if (
        not all(
            scale is not None
            and scale.device == q.device
            and scale.dtype == torch.float32
            and scale.is_contiguous()
            and (scale.numel() == 1 or scale.shape == (batch, call.heads_kv))
            for scale in scales
        )
        or scales[1].numel() != scales[2].numel()
    ):
        return 0

    group = call.heads // call.heads_kv
    packed_rows = q.shape[0] * group
    if max(packed_rows + 64, pages * call.page_size + _BLOCK_N, key.shape[0]) >= 2**31:
        return 0
    block_m = 32 if packed_rows <= 32 * batch else 64
    shared = (block_m + 2 * _BLOCK_N) * call.dim + block_m * _BLOCK_N
    return block_m if shared + 4 * (batch + 1) + 4096 <= call.smem_budget else 0


@tilelang.jit(out_idx=[-1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def fp8_scan(
    batch,
    query_tokens,
    kv_heads,
    group,
    dim,
    pool_rows,
    table_width,
    page_size,
    block_m,
    score_scale,
    causal,
    per_head_q,
    per_head_k,
    per_head_v,
):
    block_n, threads = _BLOCK_N, 128
    heads = kv_heads * group
    tiling = GroupTiling(batch, block_m, rows_per_offset=group)
    q_shape = (query_tokens, heads, dim)
    kv_shape = (pool_rows, kv_heads, dim)
    fp8 = "float8_e4m3fn"
    softmax = make_online_softmax_with_mask_guard(1.0, "float32", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @T.prim_func
    def fp8_paged_scan(
        query: T.Tensor(q_shape, fp8),
        key: T.Tensor(kv_shape, fp8),
        value: T.Tensor(kv_shape, fp8),
        table: T.Tensor((batch, table_width), "int32"),
        lengths: T.Tensor((batch,), "int32"),
        cu: T.Tensor((batch + 1,), "int32"),
        qscale: T.Tensor((batch * kv_heads if per_head_q else 1,), "float32"),
        kscale: T.Tensor((batch * kv_heads if per_head_k else 1,), "float32"),
        vscale: T.Tensor((batch * kv_heads if per_head_v else 1,), "float32"),
        output: T.Tensor(q_shape, "bfloat16"),
    ):
        with T.Kernel(tiling.tile_upper_bound(query_tokens * group), kv_heads, threads=threads) as (
            tile,
            head,
        ):
            qs = T.alloc_shared((block_m, dim), fp8)
            ks = T.alloc_shared((block_n, dim), fp8)
            vs = T.alloc_shared((block_n, dim), fp8)
            probability = T.alloc_shared((block_m, block_n), fp8)
            scores = T.alloc_fragment((block_m, block_n), "float32")
            acc = T.alloc_fragment((block_m, dim), "float32")
            peak = T.alloc_fragment((block_m,), "float32")
            previous = T.alloc_fragment((block_m,), "float32")
            alpha = T.alloc_fragment((block_m,), "float32")
            panel_mass = T.alloc_fragment((block_m,), "float32")
            mass = T.alloc_fragment((block_m,), "float32")
            cumulative = T.alloc_shared((batch + 1,), "int32")
            low = T.alloc_local((1,), "int32")
            high = T.alloc_local((1,), "int32")
            owner = T.alloc_local((1,), "int32")
            first = T.alloc_local((1,), "int32")
            ready = T.alloc_barrier(threads)
            tiling.cumsum_offsets(cu, cumulative)
            if tile < cumulative[batch]:
                tiling.decode(tile, cumulative, low, high, owner, first)
                request = owner[0]
                row0 = first[0]
                query_start = cu[request]
                query_count = cu[request + 1] - query_start
                rows = query_count * group
                length = lengths[request]
                align = length - query_count
                scale_index = request * kv_heads + head
                qk_factor = (
                    qscale[scale_index if per_head_q else 0]
                    * kscale[scale_index if per_head_k else 0]
                    * score_scale
                )
                v_factor = vscale[scale_index if per_head_v else 0]
                for row, channel in T.Parallel(block_m, dim, coalesced_width=8):
                    index = row0 + row
                    qs[row, channel] = T.if_then_else(
                        index < rows,
                        query[query_start + index // group, head * group + index % group, channel],
                        T.cast(0, fp8),
                    )
                T.clear(acc)
                T.clear(mass)
                T.fill(peak, -1e38)
                end = (
                    T.min(length, align + T.min(row0 + block_m - 1, rows - 1) // group + 1)
                    if causal
                    else length
                )
                for panel in T.serial(T.ceildiv(T.max(end, 0), block_n)):
                    start = panel * block_n
                    physical = table[request, start // page_size] * page_size + start % page_size
                    if start + block_n <= length:
                        T.tma_copy(key[physical : physical + block_n, head, :], ks, barrier=ready)
                        T.tma_copy(value[physical : physical + block_n, head, :], vs, barrier=ready)
                        T.barrier_arrive(ready)
                        T.barrier_wait(ready, panel % 2)
                    else:
                        for row, channel in T.Parallel(block_n, dim, coalesced_width=8):
                            ks[row, channel] = T.if_then_else(
                                start + row < length,
                                key[physical + row, head, channel],
                                T.cast(0, fp8),
                            )
                            vs[row, channel] = T.if_then_else(
                                start + row < length,
                                value[physical + row, head, channel],
                                T.cast(0, fp8),
                            )
                    T.gemm(
                        qs,
                        ks,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    full_panel = (row0 + block_m <= rows) & (start + block_n <= length)
                    if causal:
                        full_panel = full_panel & (start + block_n <= align + row0 // group + 1)
                    if full_panel:
                        for row, column in T.Parallel(block_m, block_n):
                            scores[row, column] = scores[row, column] * qk_factor
                    else:
                        for row, column in T.Parallel(block_m, block_n):
                            position = align + (row0 + row) // group
                            valid = (row0 + row < rows) & (start + column < length)
                            if causal:
                                valid = valid & (start + column <= position)
                            scores[row, column] = T.if_then_else(
                                valid, scores[row, column] * qk_factor, -T.infinity("float32")
                            )
                    softmax(scores, peak, previous, alpha, panel_mass, mass)
                    for row, column in T.Parallel(block_m, block_n):
                        probability[row, column] = T.cast(
                            scores[row, column] * _PROBABILITY_FACTOR, fp8
                        )
                    rescale(acc, alpha)
                    T.gemm(probability, vs, acc, policy=T.GemmWarpPolicy.FullRow)
                for row, channel in T.Parallel(block_m, dim):
                    index = row0 + row
                    if index < rows:
                        output[
                            query_start + index // group, head * group + index % group, channel
                        ] = T.if_then_else(
                            mass[row] > 0,
                            acc[row, channel] / mass[row] * (v_factor / _PROBABILITY_FACTOR),
                            0.0,
                        )

    return fp8_paged_scan


def fp8_forward(call, q, key, value, lengths, table, cu, scales, block_m):
    batch, pages = table.shape
    group = call.heads // call.heads_kv
    shared = (block_m + 4 * _BLOCK_N) * call.dim + block_m * _BLOCK_N
    enough_panels = pages * call.page_size >= 8 * _BLOCK_N
    enough_rows = q.shape[0] * group >= 2 * batch * block_m
    fits = shared + 4 * (batch + 1) + 4096 <= call.smem_budget
    scan = overlap_scan if enough_panels and enough_rows and fits else fp8_scan
    kernel = scan(
        batch,
        q.shape[0],
        call.heads_kv,
        group,
        call.dim,
        key.shape[0],
        pages,
        call.page_size,
        block_m,
        _score_scale(call),
        call.is_causal,
        *(scale.numel() != 1 for scale in scales),
    )
    return kernel(q, key, value, table, lengths, cu, *(scale.view(-1) for scale in scales))
