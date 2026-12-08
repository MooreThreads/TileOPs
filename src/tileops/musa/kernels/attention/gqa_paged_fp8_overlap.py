"""Direct FP8 paged attention with distinct QK and PV TCE groups."""

import tilelang
import tilelang.language as T
from tilelang.musa import language as M

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.grouped_tiling import GroupTiling

_BLOCK_N = 64
_PROBABILITY_FACTOR = 256.0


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

    @T.macro
    def load_panel(key, value, table, ks, vs, ready, request, head, length, panel, slot):
        start = panel * block_n
        physical = table[request, start // page_size] * page_size + start % page_size
        if start + block_n <= length:
            T.tma_copy(
                key[physical : physical + block_n, head, :], ks[slot, :, :], barrier=ready[slot]
            )
            T.tma_copy(
                value[physical : physical + block_n, head, :], vs[slot, :, :], barrier=ready[slot]
            )
            T.barrier_arrive(ready[slot])
        else:
            for row, channel in T.Parallel(block_n, dim, coalesced_width=8):
                ks[slot, row, channel] = T.if_then_else(
                    start + row < length, key[physical + row, head, channel], T.cast(0, fp8)
                )
                vs[slot, row, channel] = T.if_then_else(
                    start + row < length, value[physical + row, head, channel], T.cast(0, fp8)
                )

    @T.macro
    def wait_tile(ready, panel, length):
        if (panel + 1) * block_n <= length:
            T.barrier_wait(ready[panel % 2], panel // 2 % 2)

    @T.macro
    def normalize_scores(
        scores,
        peak,
        previous,
        alpha,
        panel_mass,
        mass,
        row0,
        rows,
        start,
        length,
        align,
        qk_factor,
        force_full,
    ):
        full_panel = (row0 + block_m <= rows) & (start + block_n <= length)
        if causal:
            full_panel = full_panel & (start + block_n <= align + row0 // group + 1)
        if force_full or full_panel:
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

    @T.macro
    def stage_probabilities(scores, probability):
        for row, column in T.Parallel(block_m, block_n):
            probability[row, column] = T.cast(scores[row, column] * _PROBABILITY_FACTOR, fp8)

    @T.prim_func
    def fp8_paged_partial_wait(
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
            ks = T.alloc_shared((2, block_n, dim), fp8)
            vs = T.alloc_shared((2, block_n, dim), fp8)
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
            ready = T.alloc_barrier([threads, threads])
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
                panels = T.ceildiv(T.max(end, 0), block_n)
                if panels > 0:
                    load_panel(key, value, table, ks, vs, ready, request, head, length, 0, 0)
                    if panels > 1:
                        load_panel(key, value, table, ks, vs, ready, request, head, length, 1, 1)
                    wait_tile(ready, 0, length)
                    T.gemm(
                        qs,
                        ks[0, :, :],
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                        wg_wait=-1,
                    )
                    M.warpgroup_commit_batch()
                    M.warpgroup_wait(0)
                    normalize_scores(
                        scores,
                        peak,
                        previous,
                        alpha,
                        panel_mass,
                        mass,
                        row0,
                        rows,
                        0,
                        length,
                        align,
                        qk_factor,
                        False,
                    )
                    stage_probabilities(scores, probability)
                    full_end = length
                    if causal:
                        full_end = T.min(full_end, align + row0 // group + 1)
                    first_masked = T.if_then_else(
                        row0 + block_m <= rows,
                        T.min(panels, T.max(1, full_end // block_n)),
                        1,
                    )
                    for panel in T.serial(1, first_masked):
                        slot = panel % 2
                        previous_slot = 1 - slot
                        wait_tile(ready, panel, length)
                        T.gemm(
                            qs,
                            ks[slot, :, :],
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        M.warpgroup_commit_batch()
                        T.gemm(
                            probability,
                            vs[previous_slot, :, :],
                            acc,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        M.warpgroup_commit_batch()
                        M.warpgroup_wait(1)
                        normalize_scores(
                            scores,
                            peak,
                            previous,
                            alpha,
                            panel_mass,
                            mass,
                            row0,
                            rows,
                            panel * block_n,
                            length,
                            align,
                            qk_factor,
                            True,
                        )
                        M.warpgroup_wait(0)
                        if panel + 1 < panels:
                            load_panel(
                                key,
                                value,
                                table,
                                ks,
                                vs,
                                ready,
                                request,
                                head,
                                length,
                                panel + 1,
                                previous_slot,
                            )
                        rescale(acc, alpha)
                        stage_probabilities(scores, probability)
                    for panel in T.serial(first_masked, panels):
                        slot = panel % 2
                        previous_slot = 1 - slot
                        wait_tile(ready, panel, length)
                        T.gemm(
                            qs,
                            ks[slot, :, :],
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        M.warpgroup_commit_batch()
                        T.gemm(
                            probability,
                            vs[previous_slot, :, :],
                            acc,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        M.warpgroup_commit_batch()
                        M.warpgroup_wait(1)
                        normalize_scores(
                            scores,
                            peak,
                            previous,
                            alpha,
                            panel_mass,
                            mass,
                            row0,
                            rows,
                            panel * block_n,
                            length,
                            align,
                            qk_factor,
                            False,
                        )
                        M.warpgroup_wait(0)
                        if panel + 1 < panels:
                            load_panel(
                                key,
                                value,
                                table,
                                ks,
                                vs,
                                ready,
                                request,
                                head,
                                length,
                                panel + 1,
                                previous_slot,
                            )
                        rescale(acc, alpha)
                        stage_probabilities(scores, probability)
                    T.gemm(
                        probability,
                        vs[(panels - 1) % 2, :, :],
                        acc,
                        policy=T.GemmWarpPolicy.FullRow,
                        wg_wait=-1,
                    )
                    M.warpgroup_commit_batch()
                    M.warpgroup_wait(0)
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

    return fp8_paged_partial_wait
