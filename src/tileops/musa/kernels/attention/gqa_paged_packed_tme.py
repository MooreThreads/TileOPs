"""Three-slot TME prefetch for grouped prefill over padded KV rows."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    finite_max_floor,
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling

_BLOCK_N = 64
_TME_LINE_BYTES = 128


def packed_wide_schedule(call, q, batch, scale, mixed_fp8_cache):
    row_bytes = call.dim * q.element_size()
    if (
        call.arch != 31
        or row_bytes % _TME_LINE_BYTES
        or scale <= 0
        or call.uses_sliding_window
        or call.fuse_rope
        or call.has_sinks
        or call.softcap
        or call.return_lse
    ):
        return None
    if row_bytes == _TME_LINE_BYTES and not mixed_fp8_cache:
        block_m, consumers, stages = 256, 512, 2
    elif mixed_fp8_cache and row_bytes % (2 * _TME_LINE_BYTES) == 0:
        block_m, consumers, stages = 128, 256, 3
    else:
        return None
    shared = (block_m + 2 * stages * _BLOCK_N) * row_bytes
    shared += block_m * _BLOCK_N * q.element_size()
    if q.shape[0] < 2 * block_m * batch or shared + 4096 > call.smem_budget:
        return None
    return block_m, consumers, stages


@lru_cache(maxsize=64)
@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
    compile_flags=["-O3", "-DENABLE_BF16"],
)
def packed_wide_scan(
    batch,
    total_q,
    heads_kv,
    group,
    dim,
    causal,
    left,
    right,
    scale,
    dtype,
    block_m,
    consumers,
    stages,
):
    block_n = _BLOCK_N
    consumer_squads = tuple(range(consumers // 128))
    heads = heads_kv * group
    pool_rows = T.dynamic("pool_rows")
    tiling = GroupTiling(batch, block_m)
    score_scale = scale * LOG2E
    floor = finite_max_floor(score_scale)
    softmax = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @T.prim_func
    def packed_wide_attention(
        q: T.Tensor((total_q, heads, dim), dtype),
        key: T.Tensor((pool_rows, heads_kv, dim), dtype),
        value: T.Tensor((pool_rows, heads_kv, dim), dtype),
        lengths: T.Tensor((batch,), "int32"),
        offsets: T.Tensor((batch + 1,), "int32"),
        cu: T.Tensor((batch + 1,), "int32"),
        out: T.Tensor((total_q, heads, dim), dtype),
    ):
        with T.Kernel(tiling.tile_upper_bound(total_q), heads, threads=consumers + 128) as (
            tile,
            query_head,
        ):
            head = query_head // group
            qs = T.alloc_shared((block_m, dim), dtype)
            ks = T.alloc_shared((stages, block_n, dim), dtype)
            vs = T.alloc_shared((stages, block_n, dim), dtype)
            prob = T.alloc_shared((block_m, block_n), dtype)
            scores = T.alloc_fragment((block_m, block_n), "float32")
            acc = T.alloc_fragment((block_m, dim), "float32")
            peak = T.alloc_fragment((block_m,), "float32")
            previous = T.alloc_fragment((block_m,), "float32")
            alpha = T.alloc_fragment((block_m,), "float32")
            panel_mass = T.alloc_fragment((block_m,), "float32")
            mass = T.alloc_fragment((block_m,), "float32")
            owner = T.alloc_local((1,), "int32")
            local_tile = T.alloc_local((1,), "int32")
            ready = T.alloc_barrier([1] * stages)
            free = T.alloc_barrier([consumers] * stages)
            owner[0] = -1
            local_tile[0] = tile
            for candidate_request in T.serial(batch):
                if owner[0] < 0:
                    request_tiles = T.ceildiv(
                        cu[candidate_request + 1] - cu[candidate_request], block_m
                    )
                    if local_tile[0] < request_tiles:
                        owner[0] = candidate_request
                    else:
                        local_tile[0] -= request_tiles
            if owner[0] >= 0:
                request = owner[0]
                row0 = local_tile[0] * block_m
                query_start = cu[request]
                query_count = cu[request + 1] - query_start
                rows = query_count
                length = lengths[request]
                align = length - query_count
                first_panel = T.max(0, align + row0 - left) // block_n if left >= 0 else 0
                last_query = align + T.min(row0 + block_m - 1, rows - 1)
                if causal:
                    end = T.min(length, last_query + 1)
                elif right >= 0:
                    end = T.min(length, last_query + right + 1)
                else:
                    end = length
                panels = T.max(0, T.ceildiv(end, block_n) - first_panel)
                lane = T.get_thread_binding()
                with T.ws(consumers // 128):
                    if lane == consumers:
                        for panel in T.serial(panels):
                            slot = panel % stages
                            if panel >= stages:
                                T.barrier_wait(free[slot], panel // stages % 2 ^ 1)
                            physical = offsets[request] + (first_panel + panel) * block_n
                            T.tma_copy(
                                key[physical : physical + block_n, head, :],
                                ks[slot, :, :],
                                barrier=ready[slot],
                            )
                            T.tma_copy(
                                value[physical : physical + block_n, head, :],
                                vs[slot, :, :],
                                barrier=ready[slot],
                            )
                            T.barrier_arrive(ready[slot])
                with T.ws(*consumer_squads):
                    for row, channel in T.Parallel(block_m, dim):
                        index = row0 + row
                        qs[row, channel] = T.if_then_else(
                            index < rows,
                            q[query_start + index, query_head, channel],
                            0,
                        )
                    T.clear(acc)
                    T.clear(mass)
                    T.fill(peak, floor)
                    T.sync_threads(9, consumers)
                    for panel in T.serial(panels):
                        start = (first_panel + panel) * block_n
                        slot = panel % stages
                        T.barrier_wait(ready[slot], panel // stages % 2)
                        T.gemm(
                            qs,
                            ks[slot, :, :],
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        T.wait_sqmma()
                        full = (row0 + block_m <= rows) & (start + block_n <= length)
                        if causal:
                            full = full & (start + block_n - 1 <= align + row0)
                        elif right >= 0:
                            full = full & (start + block_n - 1 <= align + row0 + right)
                        if left >= 0:
                            full = full & (start >= align + row0 + block_m - 1 - left)
                        if not full:
                            for row, column in T.Parallel(block_m, block_n):
                                position = align + row0 + row
                                valid = (row0 + row < rows) & (start + column < length)
                                if causal:
                                    valid = valid & (start + column <= position)
                                elif right >= 0:
                                    valid = valid & (start + column <= position + right)
                                if left >= 0:
                                    valid = valid & (start + column >= position - left)
                                scores[row, column] = T.if_then_else(
                                    valid, scores[row, column], -T.infinity("float32")
                                )
                        softmax(scores, peak, previous, alpha, panel_mass, mass)
                        T.copy(scores, prob)
                        rescale(acc, alpha)
                        T.sync_threads(9, consumers)
                        T.gemm(
                            prob, vs[slot, :, :], acc, policy=T.GemmWarpPolicy.FullRow, wg_wait=-1
                        )
                        T.wait_sqmma()
                        T.barrier_arrive(free[slot])
                    for row, channel in T.Parallel(block_m, dim):
                        index = row0 + row
                        if index < rows:
                            out[query_start + index, query_head, channel] = T.if_then_else(
                                mass[row] > 0, acc[row, channel] / mass[row], 0
                            )

    return packed_wide_attention
