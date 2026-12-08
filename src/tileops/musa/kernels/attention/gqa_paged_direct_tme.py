"""Non-packed direct-paged scan with one K/V slot and a separate issuer."""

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

_BLOCK_M, _BLOCK_N = 192, 64


def can_use_direct_wide(call, q, batch):
    row_bytes = call.dim * q.element_size()
    shared = (_BLOCK_M + 2 * _BLOCK_N) * row_bytes
    shared += _BLOCK_M * _BLOCK_N * q.element_size()
    return q.shape[0] >= 2 * _BLOCK_M * batch and shared + 4096 <= call.smem_budget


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
def direct_wide_scan(
    batch,
    total_q,
    heads_kv,
    group,
    dim,
    pool_rows,
    pages,
    page_size,
    causal,
    left,
    right,
    scale,
    dtype,
    schedule=(_BLOCK_M, 384, 1),
):
    block_m, consumers, stages = schedule
    block_n = _BLOCK_N
    consumer_squads = tuple(range(consumers // 128))
    heads = heads_kv * group
    tiling = GroupTiling(batch, block_m)
    score_scale = scale * LOG2E
    floor = finite_max_floor(score_scale)
    softmax = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @T.prim_func
    def direct_wide_attention(
        q: T.Tensor((total_q, heads, dim), dtype),
        key: T.Tensor((pool_rows, heads_kv, dim), dtype),
        value: T.Tensor((pool_rows, heads_kv, dim), dtype),
        lengths: T.Tensor((batch,), "int32"),
        table: T.Tensor((batch, pages), "int32"),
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
            query_ready = T.alloc_barrier(1)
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
                full_query = row0 + block_m <= rows
                lane = T.get_thread_binding()
                with T.ws(consumers // 128):
                    if lane == consumers:
                        if full_query:
                            base = query_start + row0
                            T.tma_copy(
                                q[base : base + block_m, query_head, :], qs, barrier=query_ready
                            )
                            T.barrier_arrive(query_ready)
                        for panel in T.serial(panels):
                            slot = panel % stages
                            if panel >= stages:
                                T.barrier_wait(free[slot], panel // stages % 2 ^ 1)
                            start = (first_panel + panel) * block_n
                            physical = (
                                table[request, start // page_size] * page_size + start % page_size
                            )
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
                    if full_query:
                        T.barrier_wait(query_ready, 0)
                    else:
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
                        if start + block_n > length:
                            for row, channel in T.Parallel(block_n, dim):
                                if start + row >= length:
                                    ks[slot, row, channel] = 0
                                    vs[slot, row, channel] = 0
                            T.sync_threads(9, consumers)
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

    return direct_wide_attention
