"""Native MUSA MLA attention over a paged latent cache."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import MLAPagedFwdInterface
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.attention.mla_paged_fp8 import decode_fp8_pages
from tileops.musa.kernels.attention.mla_paged_prefetch import (
    paged_sqmma_prefetch,
    paged_sqmma_warp_merge,
)

_SQMMA_BLOCK_HEADS = 64
_PREFETCH_MIN_PAGES_PER_SPLIT = 16
_PREFETCH_DIRECT_MAX_PAGES = 128
_FP8_SCRATCH_BYTES = 256 << 20
_FP8_PAGES_PER_SPLIT = 32


def _prefetch_tail_wave(grid, pages, resident_ctas):
    """Fill an underused last wave without splitting any of the complete waves."""
    tail_tiles = grid % resident_ctas
    if not tail_tiles:
        return None
    split_budget = min(resident_ctas // tail_tiles, pages // _PREFETCH_MIN_PAGES_PER_SPLIT, 32)
    if split_budget < 2:
        return None
    return grid - tail_tiles, tail_tiles, tilelang.cdiv(pages, split_budget)


def _sqmma_page_schedule(batch, heads, queries, pages, sm_count):
    """Balance page scan work per CTA against query parallelism and merge traffic."""
    independent_tiles = batch * (heads // _SQMMA_BLOCK_HEADS)
    grid = independent_tiles * queries
    direct_grid = 2 * sm_count
    direct_pages = (
        _PREFETCH_DIRECT_MAX_PAGES
        if independent_tiles >= direct_grid
        else _PREFETCH_DIRECT_MAX_PAGES // 2
    )
    if grid >= direct_grid and _PREFETCH_MIN_PAGES_PER_SPLIT <= pages <= direct_pages:
        return grid, pages, True
    if 2 * grid <= sm_count:
        return grid, 4, False
    query_dependent_grid = independent_tiles < direct_grid <= grid
    target_splits = (
        4
        if pages > 2 * _PREFETCH_DIRECT_MAX_PAGES or (query_dependent_grid and pages > direct_pages)
        else 2
    )
    return grid, tilelang.cdiv(pages, target_splits), False


@functools.lru_cache(maxsize=64)
def _paged_scores(heads, sq, dim, page_size, dtype, cache_dtype, causal, scale, quantized):
    @tilelang.jit(out_idx=[])
    def build():
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        width = T.dynamic("width")

        @T.prim_func
        def main(
            q: T.Tensor((batch, sq, heads, dim), dtype),
            cache: T.Tensor((pages, page_size, dim), cache_dtype),
            table: T.Tensor((batch, width), "int32"),
            lengths: T.Tensor((batch,), "int32"),
            kv_scale: T.Tensor((1,), "float32"),
            scores: T.Tensor((batch, sq, heads, width * page_size), "float32"),
        ):
            with T.Kernel(batch * sq * heads, T.ceildiv(width * page_size, 128), threads=128) as (
                row,
                tile,
            ):
                batch_index = row // (sq * heads)
                query = row // heads % sq
                head = row % heads
                for index in T.Parallel(128):
                    position = tile * 128 + index
                    if position < width * page_size:
                        valid = T.alloc_var("bool", position < lengths[batch_index])
                        if causal:
                            valid = valid & (position <= lengths[batch_index] - sq + query)
                        dot = T.alloc_var("float32", 0)
                        if valid:
                            page = table[batch_index, position // page_size]
                            for channel in T.serial(dim):
                                key = T.alloc_var(
                                    "float32",
                                    T.cast(cache[page, position % page_size, channel], "float32"),
                                )
                                if quantized:
                                    key = key * kv_scale[0]
                                dot += T.cast(q[batch_index, query, head, channel], "float32") * key
                        scores[batch_index, query, head, position] = T.if_then_else(
                            valid, dot * T.float32(scale), -T.infinity("float32")
                        )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _paged_reduce(heads, sq, dim, dim_v, page_size, dtype, cache_dtype, quantized):
    @tilelang.jit(out_idx=[])
    def build():
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        width = T.dynamic("width")

        @T.prim_func
        def main(
            scores: T.Tensor((batch, sq, heads, width * page_size), "float32"),
            cache: T.Tensor((pages, page_size, dim), cache_dtype),
            table: T.Tensor((batch, width), "int32"),
            lengths: T.Tensor((batch,), "int32"),
            kv_scale: T.Tensor((1,), "float32"),
            output: T.Tensor((batch, sq, heads, dim_v), dtype),
            lse: T.Tensor((batch, heads, sq), "float32"),
        ):
            with T.Kernel(batch * sq * heads, T.ceildiv(dim_v, 128), threads=128) as (row, tile):
                batch_index = row // (sq * heads)
                query = row // heads % sq
                head = row % heads
                for index in T.Parallel(128):
                    channel = tile * 128 + index
                    if channel < dim_v:
                        maximum = T.alloc_var("float32", -T.infinity("float32"))
                        normalizer = T.alloc_var("float32", 0)
                        value = T.alloc_var("float32", 0)
                        for position in T.serial(lengths[batch_index]):
                            score = scores[batch_index, query, head, position]
                            if score != -T.infinity("float32"):
                                new_max = T.max(maximum, score)
                                old_factor = T.exp(maximum - new_max)
                                weight = T.exp(score - new_max)
                                page = table[batch_index, position // page_size]
                                item = T.alloc_var(
                                    "float32",
                                    T.cast(cache[page, position % page_size, channel], "float32"),
                                )
                                if quantized:
                                    item = item * kv_scale[0]
                                value = value * old_factor + weight * item
                                normalizer = normalizer * old_factor + weight
                                maximum = new_max
                        output[batch_index, query, head, channel] = T.cast(
                            T.if_then_else(normalizer > 0, value / normalizer, T.float32(0)), dtype
                        )
                        if channel == 0:
                            lse[batch_index, head, query] = T.if_then_else(
                                normalizer > 0, maximum + T.log(normalizer), -T.infinity("float32")
                            )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _paged_sqmma(heads, sq, width, pages_per_split, dtype, causal, scale, block_n=64, staged=False):
    block_m = _SQMMA_BLOCK_HEADS
    splits = tilelang.cdiv(width, pages_per_split)
    scale2 = scale * LOG2E
    prescale = staged or scale <= 0
    page_panels = 64 // block_n
    splits_m = heads // block_m
    lane_layout = T.Fragment(
        (block_m, 8),
        forward_thread_fn=lambda row, lane: row // 32 * 128 + row % 16 * 8 + lane,
        forward_index_fn=lambda row, lane: row % 32 // 16,
    )
    prob_layout = T.Fragment(
        (block_m, block_n),
        forward_thread_fn=lambda row, col: row // 32 * 128 + row % 16 * 8 + col % 8,
        forward_index_fn=lambda row, col: row % 32 // 16 * (block_n // 8) + col // 8,
    )

    @tilelang.jit(
        out_idx=[],
        target="musa",
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": True,
            "tl.disable_thread_storage_sync": True,
            "tl.disable_safe_memory_legalize": True,
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": True,
            "tl.enable_reduce_burst": True,
        },
    )
    def build():
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")

        @T.macro
        def attend(q, cache, table, lengths, partial, lse, kv_scale):
            with T.Kernel(splits_m * sq * splits, batch, threads=block_m * 4) as (tile, request):
                head = tile % splits_m * block_m
                query = tile // splits_m % sq
                split = tile // (splits_m * sq)
                q_latent = T.alloc_shared((block_m, 512), dtype)
                q_rope = T.alloc_shared((block_m, 64), dtype)
                latent = T.alloc_shared((block_n, 512), dtype)
                rope = T.alloc_shared((block_n, 64), dtype)
                prob = T.alloc_shared((block_m, block_n), dtype)
                q_ready = T.alloc_barrier(1)
                k_ready = T.alloc_barrier([1] * 4)
                v_ready = T.alloc_barrier([1] * 4)
                score = T.alloc_fragment((block_m, block_n), "float32")
                packed_prob = T.alloc_fragment((block_m, block_n), dtype)
                out = T.alloc_fragment((block_m, 512), "float32")
                peak = T.alloc_fragment((block_m,), "float32")
                panel_max = T.alloc_fragment((block_m,), "float32")
                keep = T.alloc_fragment((block_m,), "float32")
                denom = T.alloc_fragment((block_m,), "float32")
                lane_sum = T.alloc_fragment((block_m, 8), "float32")
                T.annotate_layout({lane_sum: lane_layout, packed_prob: prob_layout})
                length = lengths[request]
                applied_scale = kv_scale[0] * T.float32(scale2) if staged else T.float32(scale2)
                visible = length - (sq - query - 1 if causal else 0)
                first_panel = split * pages_per_split * page_panels
                panels = T.min(
                    pages_per_split * page_panels,
                    T.ceildiv(T.max(visible, 0), block_n) - first_panel,
                )
                if panels > 0:
                    if T.get_thread_binding() == 0:
                        T.tma_copy(
                            q[request, query, head : head + block_m, :512],
                            q_latent,
                            barrier=q_ready,
                        )
                        T.tma_copy(
                            q[request, query, head : head + block_m, 512:576],
                            q_rope,
                            barrier=q_ready,
                        )
                        T.barrier_arrive(q_ready)
                    T.clear(out)
                    T.clear(lane_sum)
                    T.fill(peak, -T.infinity("float32"))
                    T.barrier_wait(q_ready, 0)
                    for panel in T.serial(panels):
                        index = first_panel + panel
                        logical_page = index // page_panels
                        bank = panel % 4
                        phase = (panel // 4) % 2
                        start = index % page_panels * block_n
                        T.annotate_layout(
                            {latent: tilelang.layout.make_sqmma_swizzled_layout(latent)},
                            allow_reannotation=True,
                        )
                        if T.get_thread_binding() == 0:
                            page = (
                                request * width + logical_page
                                if staged
                                else table[request, logical_page]
                            )
                            T.tma_copy(
                                cache[page, start : start + block_n, :512],
                                latent,
                                barrier=k_ready[bank],
                            )
                            T.tma_copy(
                                cache[page, start : start + block_n, 512:576],
                                rope,
                                barrier=k_ready[bank],
                            )
                            T.barrier_arrive(k_ready[bank])
                        T.barrier_wait(k_ready[bank], phase)
                        T.gemm(
                            q_latent,
                            latent,
                            score,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        T.gemm(
                            q_rope, rope, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow
                        )
                        T.sync_threads()
                        T.annotate_layout(
                            {
                                latent: tilelang.layout.make_sqmma_swizzled_layout(
                                    latent, continuity=128, k_major=False
                                )
                            },
                            allow_reannotation=True,
                        )
                        if T.get_thread_binding() == 0:
                            page = (
                                request * width + logical_page
                                if staged
                                else table[request, logical_page]
                            )
                            T.tma_copy(
                                cache[page, start : start + block_n, :512],
                                latent,
                                barrier=v_ready[bank],
                            )
                            T.barrier_arrive(v_ready[bank])
                        if prescale:
                            for row, col in T.Parallel(block_m, block_n):
                                score[row, col] *= applied_scale
                        if (index + 1) * block_n > visible:
                            for row, col in T.Parallel(block_m, block_n):
                                if index * block_n + col >= visible:
                                    score[row, col] = -T.infinity("float32")
                        T.reduce_max(score, panel_max, dim=1)
                        for row in T.Parallel(block_m):
                            panel_peak = panel_max[row] if prescale else panel_max[row] * scale2
                            new_peak = T.max(peak[row], panel_peak)
                            keep[row] = T.exp2(peak[row] - new_peak)
                            peak[row] = new_peak
                        for row, lane in T.Parallel(block_m, 8):
                            for chunk in T.unroll(block_n // 32):
                                for pack in T.vectorized(4):
                                    col = chunk * 32 + pack * 8 + lane
                                    scaled = (
                                        score[row, col] if prescale else score[row, col] * scale2
                                    )
                                    score[row, col] = T.exp2(scaled - peak[row])
                                    packed_prob[row, col] = T.cast(score[row, col], dtype)
                        for row, lane in T.Parallel(block_m, 8):
                            subtotal = T.alloc_var("float32", 0)
                            for group in T.unroll(block_n // 8):
                                subtotal += score[row, group * 8 + lane]
                            lane_sum[row, lane] = lane_sum[row, lane] * keep[row] + subtotal
                            for chunk in T.unroll(512 // 32):
                                for pack in T.vectorized(4):
                                    out[row, chunk * 32 + pack * 8 + lane] *= keep[row]
                        T.copy(packed_prob, prob)
                        T.barrier_wait(v_ready[bank], phase)
                        if not staged and (index + 1) * block_n > length:
                            for col, channel in T.Parallel(block_n, 512):
                                if index * block_n + col >= length:
                                    latent[col, channel] = T.cast(0, dtype)
                        T.sync_threads()
                        T.gemm(prob, latent, out, policy=T.GemmWarpPolicy.FullRow)
                        T.sync_threads()
                    T.reduce_sum(lane_sum, denom, dim=1)
                    for row in T.Parallel(block_m):
                        lse[request, query, split, head + row] = peak[row] + T.log2(denom[row])
                        denom[row] = (kv_scale[0] if staged else T.float32(1)) / denom[row]
                    for row, lane in T.Parallel(block_m, 8):
                        for chunk in T.unroll(512 // 32):
                            for pack in T.vectorized(4):
                                out[row, chunk * 32 + pack * 8 + lane] *= denom[row]
                    T.copy(out, partial[request, query, split, head : head + block_m, :])

        if staged:

            @T.prim_func
            def staged_main(
                q: T.Tensor((batch, sq, heads, 576), dtype),
                cache: T.Tensor((pages, 64, 576), dtype),
                lengths: T.Tensor((batch,), "int32"),
                partial: T.Tensor((batch, sq, splits, heads, 512), "float32"),
                lse: T.Tensor((batch, sq, splits, heads), "float32"),
                kv_scale: T.Tensor((1,), "float32"),
            ):
                attend(q, cache, None, lengths, partial, lse, kv_scale)

            return staged_main

        @T.prim_func
        def main(
            q: T.Tensor((batch, sq, heads, 576), dtype),
            cache: T.Tensor((pages, 64, 576), dtype),
            table: T.Tensor((batch, width), "int32"),
            lengths: T.Tensor((batch,), "int32"),
            partial: T.Tensor((batch, sq, splits, heads, 512), "float32"),
            lse: T.Tensor((batch, sq, splits, heads), "float32"),
        ):
            attend(q, cache, table, lengths, partial, lse, None)

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _paged_sqmma_merge(heads, sq, width, pages_per_split, dtype, causal):
    splits = tilelang.cdiv(width, pages_per_split)
    split_pad = 1 << (splits - 1).bit_length()

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_fast_math": True})
    def build():
        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            partial: T.Tensor((batch, sq, splits, heads, 512), "float32"),
            lse: T.Tensor((batch, sq, splits, heads), "float32"),
            lengths: T.Tensor((batch,), "int32"),
            output: T.Tensor((batch, sq, heads, 512), dtype),
            output_lse: T.Tensor((batch, heads, sq), "float32"),
        ):
            with T.Kernel(heads * sq, batch, 4, threads=128) as (row, request, tile):
                head = row % heads
                query = row // heads
                visible = lengths[request] - (sq - query - 1 if causal else 0)
                live_splits = T.ceildiv(T.max(visible, 0), pages_per_split * 64)
                weights = T.alloc_fragment((split_pad,), "float32")
                maximum = T.alloc_fragment((1,), "float32")
                normalizer = T.alloc_fragment((1,), "float32")
                contributions = T.alloc_fragment((split_pad, 128), "float32")
                result = T.alloc_fragment((128,), "float32")
                for split in T.Parallel(split_pad):
                    weights[split] = T.if_then_else(
                        split < live_splits,
                        lse[request, query, split, head],
                        -T.infinity("float32"),
                    )
                T.reduce_max(weights, maximum, dim=0)
                for split in T.Parallel(split_pad):
                    weights[split] = T.if_then_else(
                        split < live_splits, T.exp2(weights[split] - maximum[0]), 0.0
                    )
                T.reduce_sum(weights, normalizer, dim=0)
                for split, channel in T.Parallel(split_pad, 128):
                    contributions[split, channel] = T.if_then_else(
                        split < live_splits,
                        partial[request, query, split, head, tile * 128 + channel] * weights[split],
                        T.float32(0),
                    )
                T.reduce_sum(contributions, result, dim=0)
                for channel in T.Parallel(128):
                    output[request, query, head, tile * 128 + channel] = T.if_then_else(
                        live_splits > 0, result[channel] / normalizer[0], 0.0
                    )
                    if tile == 0 and channel == 0:
                        output_lse[request, head, query] = (
                            maximum[0] + T.log2(normalizer[0])
                        ) / LOG2E

        return main

    return build()


def _run_staged_fp8(call, q, cache, table, lengths, kv_scale, output, lse):
    """Decode without scale, apply it to FP32 scores and normalized FP32 values."""
    batch = q.shape[0]
    width = table.shape[1]
    pages_per_split = min(width, _FP8_PAGES_PER_SPLIT)
    splits = tilelang.cdiv(width, pages_per_split)
    page_bytes = call.page_size * call.dim * q.element_size()
    partial_bytes = call.s_q * splits * call.heads * (call.dim_v + 1) * 4
    group = min(batch, 65535, _FP8_SCRATCH_BYTES // (width * page_bytes + partial_bytes))
    if not group:
        return False

    decoded = torch.empty((group * width, call.page_size, call.dim), dtype=q.dtype, device=q.device)
    partial_shape = (group, call.s_q, splits, call.heads)
    partial = torch.empty((*partial_shape, call.dim_v), dtype=torch.float32, device=q.device)
    partial_lse = torch.empty(partial_shape, dtype=torch.float32, device=q.device)
    scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
    decode = decode_fp8_pages(width)
    attend = _paged_sqmma(
        call.heads, call.s_q, width, pages_per_split, "bfloat16", call.is_causal, scale, staged=True
    )
    merge = paged_sqmma_warp_merge(
        call.heads, call.s_q, width, pages_per_split, "bfloat16", call.is_causal
    )
    for first in range(0, batch, group):
        last = min(first + group, batch)
        live = last - first
        request = slice(first, last)
        staged_cache = decoded[: live * width]
        staged_lse = partial_lse[:live]
        staged_output = partial[:live]
        seqlens = lengths[request]
        decode(cache, table[request], seqlens, staged_cache)
        attend(q[request], staged_cache, seqlens, staged_output, staged_lse, kv_scale)
        merge(staged_output, staged_lse, seqlens, output[request], lse[request])
    return True


class MusaMLAPagedKernel(Kernel, MLAPagedFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16 queries"
        if call.cache_dtype not in (call.dtype, torch.float8_e4m3fn):
            return "requires matching cache dtype or float8_e4m3fn"
        if call.dim_v <= 0 or call.dim_v > call.dim or call.page_size <= 0:
            return "requires a valid value width and positive page size"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.init_config()
        dtype = self.dtype_to_str(call.dtype)
        cache_dtype = self.dtype_to_str(call.cache_dtype)
        scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
        self.scores_kernel = _paged_scores(
            call.heads,
            call.s_q,
            call.dim,
            call.page_size,
            dtype,
            cache_dtype,
            call.is_causal,
            scale,
            call.quantized,
        )
        self.reduce_kernel = _paged_reduce(
            call.heads,
            call.s_q,
            call.dim,
            call.dim_v,
            call.page_size,
            dtype,
            cache_dtype,
            call.quantized,
        )

    @property
    def default_config(self):
        return {}

    def forward(self, q, kv_cache, block_table, cache_seqlens, kv_scale=None):
        call = self.call
        batch = q.shape[0]
        output = torch.empty(
            (batch, call.s_q, call.heads, call.dim_v), dtype=q.dtype, device=q.device
        )
        lse = torch.empty((batch, call.heads, call.s_q), dtype=torch.float32, device=q.device)
        if batch:
            width = block_table.shape[1]
            sqmma_layout = (
                width
                and call.heads % _SQMMA_BLOCK_HEADS == 0
                and (call.dim, call.dim_v, call.page_size) == (576, 512, 64)
                and kv_cache.is_contiguous()
            )
            if (
                sqmma_layout
                and call.arch == 31
                and call.dtype == torch.bfloat16
                and call.cache_dtype == torch.float8_e4m3fn
                and kv_scale is not None
                and _run_staged_fp8(
                    call, q, kv_cache, block_table, cache_seqlens, kv_scale, output, lse
                )
            ):
                return output, lse
            if sqmma_layout and call.cache_dtype == call.dtype:
                grid, pages_per_split, write_final = _sqmma_page_schedule(
                    batch, call.heads, call.s_q, width, call.sm_count
                )
                dtype = self.dtype_to_str(call.dtype)
                scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
                if write_final:
                    tail_wave = (
                        _prefetch_tail_wave(grid, width, call.sm_count) if call.arch == 31 else None
                    )
                    if tail_wave is not None:
                        whole_tiles, tail_tiles, split_pages = tail_wave
                        tail_plan = (batch, whole_tiles, tail_tiles)
                        splits = tilelang.cdiv(width, split_pages)
                        scratch_shape = (tail_tiles, 1, splits, _SQMMA_BLOCK_HEADS)
                        scratch = torch.empty(
                            (*scratch_shape, call.dim_v), dtype=torch.float32, device=q.device
                        )
                        scratch_lse = torch.empty(
                            scratch_shape, dtype=torch.float32, device=q.device
                        )
                        paged_sqmma_prefetch(
                            call.heads,
                            call.s_q,
                            width,
                            split_pages,
                            dtype,
                            call.is_causal,
                            scale,
                            write_final=True,
                            tail_plan=tail_plan,
                        )(
                            q,
                            kv_cache,
                            block_table,
                            cache_seqlens,
                            output.unsqueeze(2),
                            lse,
                            scratch,
                            scratch_lse,
                        )
                        paged_sqmma_warp_merge(
                            call.heads,
                            call.s_q,
                            width,
                            split_pages,
                            dtype,
                            call.is_causal,
                            tail_plan=tail_plan,
                        )(scratch, scratch_lse, cache_seqlens, output, lse)
                        return output, lse
                    paged_sqmma_prefetch(
                        call.heads,
                        call.s_q,
                        width,
                        width,
                        dtype,
                        call.is_causal,
                        scale,
                        write_final=True,
                    )(q, kv_cache, block_table, cache_seqlens, output.unsqueeze(2), lse)
                    return output, lse
                splits = tilelang.cdiv(width, pages_per_split)
                partial_shape = (batch, call.s_q, splits, call.heads)
                partial = torch.empty(
                    (*partial_shape, call.dim_v), dtype=torch.float32, device=q.device
                )
                partial_lse = torch.empty(partial_shape, dtype=torch.float32, device=q.device)
                if pages_per_split >= _PREFETCH_MIN_PAGES_PER_SPLIT:
                    attend, merge = paged_sqmma_prefetch, paged_sqmma_warp_merge
                else:
                    attend, merge = _paged_sqmma, _paged_sqmma_merge
                attend(call.heads, call.s_q, width, pages_per_split, dtype, call.is_causal, scale)(
                    q, kv_cache, block_table, cache_seqlens, partial, partial_lse
                )
                merge(call.heads, call.s_q, width, pages_per_split, dtype, call.is_causal)(
                    partial, partial_lse, cache_seqlens, output, lse
                )
                return output, lse
            scores = torch.empty(
                (batch, call.s_q, call.heads, width * call.page_size),
                dtype=torch.float32,
                device=q.device,
            )
            scale = (
                kv_scale
                if kv_scale is not None
                else torch.empty(1, dtype=torch.float32, device=q.device)
            )
            self.scores_kernel(q, kv_cache, block_table, cache_seqlens, scale, scores)
            self.reduce_kernel(scores, kv_cache, block_table, cache_seqlens, scale, output, lse)
        return output, lse
