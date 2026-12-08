"""MP31 paged MLA with resident Q and a dedicated K producer."""

import functools

import tilelang
from tilelang import language as T

from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=64)
def paged_sqmma_prefetch(
    heads,
    sq,
    width,
    pages_per_split,
    dtype,
    causal,
    scale,
    write_final=False,
    split_segments=True,
    tail_plan=None,
):
    """Overlap next-page QK loads with PV using 192 KiB of shared memory."""
    rows, tokens = 64, 64
    slab, value_slots = (64, 4) if write_final else (128, 2)
    compute = 512
    squad_rows = rows // (compute // 128)
    row_tiles = heads // rows
    splits = tilelang.cdiv(width, pages_per_split)
    use_tail = tail_plan is not None
    if use_tail:
        batch_size, whole_tiles, tail_tiles = tail_plan
    tiles_per_request = row_tiles * sq
    scale2 = LOG2E * scale
    key_cache_policy = "cache_persist" if write_final else "cache_normal"
    value_cache_policy = "cache_once" if write_final else "cache_normal"
    key_groups, key_width = 2, 256
    segmented_keys = write_final or split_segments
    lane_layout = T.Fragment(
        (rows, 8),
        forward_thread_fn=lambda row, lane: row // squad_rows * 128 + row % 16 * 8 + lane,
        forward_index_fn=lambda row, lane: row % squad_rows // 16,
    )
    prob_layout = T.Fragment(
        (rows, tokens),
        forward_thread_fn=lambda row, col: row // squad_rows * 128 + row % 16 * 8 + col % 8,
        forward_index_fn=lambda row, col: row % squad_rows // 16 * (tokens // 8) + col // 8,
    )

    @T.macro
    def load_prefix(cache, prefix, ready, page, panel):
        bank = panel % 2
        T.tma_copy(
            cache[page, :, :64],
            prefix[bank, :, :],
            barrier=ready[bank],
            outer_cache_policy=key_cache_policy,
        )
        T.barrier_arrive(ready[bank])

    @T.macro
    def load_key(cache, table, keys, ready, request, page_index, panel):
        bank = panel % 2
        page = table[request, page_index]
        T.tma_copy(
            cache[page, :, 64:576], keys, barrier=ready[bank], outer_cache_policy=key_cache_policy
        )
        T.barrier_arrive(ready[bank])

    @T.macro
    def load_key_segment(cache, keys, ready, page, segment):
        T.tma_copy(
            cache[page, :, 64 + segment * key_width : 64 + (segment + 1) * key_width],
            keys[segment, :, :],
            barrier=ready[segment],
            outer_cache_policy=key_cache_policy,
        )
        T.barrier_arrive(ready[segment])

    @T.macro
    def consume_key_segment(query, keys, score, ready, release, panel, segment):
        T.barrier_wait(ready[segment], panel % 2)
        T.gemm(
            query[segment, :, :],
            keys[segment, :, :],
            score,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow,
        )
        T.barrier_arrive(release[segment])

    @T.macro
    def load_value(cache, values, ready, release, page, panel, channel):
        slot = channel % value_slots
        phase = channel // value_slots
        if (not write_final or channel % 2 == 0) and (panel > 0 or phase > 0):
            T.barrier_wait(release[slot // 2 if write_final else slot], phase ^ 1)
        T.tma_copy(
            cache[page, :, channel * slab : (channel + 1) * slab],
            values[slot, :, :],
            barrier=ready[slot],
            outer_cache_policy=value_cache_policy,
        )
        T.barrier_arrive(ready[slot])

    @T.macro
    def consume_value(values, prob, out, ready, release, tail, page_index, length, channel):
        slot = channel % value_slots
        T.barrier_wait(ready[slot], channel // value_slots)
        if (page_index + 1) * tokens > length:
            for token, col in T.Parallel(tokens, slab):
                if page_index * tokens + token >= length:
                    values[slot, token, col] = T.cast(0, dtype)
            T.barrier_arrive(tail)
            T.barrier_wait(tail, channel % 2)
        T.gemm(
            prob,
            values[slot, :, :],
            out,
            policy=T.GemmWarpPolicy.FullRow,
            wg_wait=-1 if write_final and channel % 2 == 0 else 0,
        )
        if not write_final or channel % 2 == 1:
            T.barrier_arrive(release[slot // 2 if write_final else slot])

    @T.macro
    def write_value(out, denom, partial, request, query, split, head, channel):
        for row, col in T.Parallel(rows, slab):
            out[row, col] *= denom[row]
        T.copy(
            out,
            partial[
                request, query, split, head : head + rows, channel * slab : (channel + 1) * slab
            ],
        )

    @T.macro
    def attend_block(
        q, cache, table, lengths, partial, lse, tail_partial, tail_lse, task, request_idx
    ):
        tid = T.get_thread_binding()
        if use_tail:
            is_tail = task >= whole_tiles
            flat_tile = T.if_then_else(is_tail, whole_tiles + (task - whole_tiles) // splits, task)
            tile = flat_tile % tiles_per_request
            request = flat_tile // tiles_per_request
            split = T.if_then_else(is_tail, (task - whole_tiles) % splits, 0)
            panel_budget = T.if_then_else(is_tail, pages_per_split, width)
        else:
            is_tail = False
            flat_tile = task
            tile = task
            request = request_idx
            split = tile // tiles_per_request
            panel_budget = pages_per_split
        head = tile % row_tiles * rows
        query = tile // row_tiles % sq
        begin = split * pages_per_split
        length = lengths[request]
        visible = length - (sq - query - 1 if causal else 0)
        panels = T.min(panel_budget, T.ceildiv(T.max(visible, 0), tokens) - begin)

        q_latent = T.alloc_shared(
            (key_groups, rows, key_width) if segmented_keys else (rows, 512), dtype
        )
        q_rope = T.alloc_shared((rows, 64), dtype)
        keys = T.alloc_shared(
            (key_groups, tokens, key_width) if segmented_keys else (tokens, 512), dtype
        )
        positions = T.alloc_shared((2, tokens, 64), dtype)
        prefix_ready = T.alloc_barrier([1, 1])
        T.annotate_layout({positions: tilelang.layout.make_sqmma_swizzled_layout(positions)})
        values = T.alloc_shared((value_slots, tokens, slab), dtype)
        prob = T.alloc_shared((1, rows, tokens), dtype)
        q_ready = T.alloc_barrier(1)
        k_ready = T.alloc_barrier([1, 1])
        k_release = T.alloc_barrier([compute, compute])
        v_ready = T.alloc_barrier([1] * value_slots)
        v_release = T.alloc_barrier([compute, compute])
        prob_ready = T.alloc_barrier(compute)
        tail_ready = T.alloc_barrier(compute)
        T.annotate_layout(
            {
                keys: tilelang.layout.make_sqmma_swizzled_layout(keys),
                values: tilelang.layout.make_sqmma_swizzled_layout(
                    values, continuity=64, k_major=False
                ),
                prob: tilelang.layout.make_sqmma_swizzled_layout(prob),
            }
        )
        if panels > 0:
            if tid == compute:
                if segmented_keys:
                    for segment in T.unroll(key_groups):
                        T.tma_copy(
                            q[
                                request,
                                query,
                                head : head + rows,
                                64 + segment * key_width : 64 + (segment + 1) * key_width,
                            ],
                            q_latent[segment, :, :],
                            barrier=q_ready,
                        )
                else:
                    T.tma_copy(
                        q[request, query, head : head + rows, 64:576],
                        q_latent,
                        barrier=q_ready,
                    )
                T.tma_copy(q[request, query, head : head + rows, :64], q_rope, barrier=q_ready)
                T.barrier_arrive(q_ready)
                load_prefix(cache, positions, prefix_ready, table[request, begin], 0)
                if segmented_keys:
                    for segment in T.unroll(key_groups):
                        load_key_segment(cache, keys, k_ready, table[request, begin], segment)
                else:
                    load_key(cache, table, keys, k_ready, request, begin, 0)
                for panel in T.serial(panels):
                    page = table[request, begin + panel]
                    load_value(cache, values, v_ready, v_release, page, panel, 0)
                    load_value(cache, values, v_ready, v_release, page, panel, 1)
                    if write_final:
                        load_value(cache, values, v_ready, v_release, page, panel, 2)
                        load_value(cache, values, v_ready, v_release, page, panel, 3)
                    if panel + 1 < panels:
                        load_prefix(
                            cache,
                            positions,
                            prefix_ready,
                            table[request, begin + panel + 1],
                            panel + 1,
                        )
                        if segmented_keys:
                            next_page = table[request, begin + panel + 1]
                            for segment in T.unroll(key_groups):
                                T.barrier_wait(k_release[segment], panel % 2)
                                load_key_segment(cache, keys, k_ready, next_page, segment)
                        else:
                            T.barrier_wait(k_release[panel % 2], panel // 2 % 2)
                            load_key(
                                cache,
                                table,
                                keys,
                                k_ready,
                                request,
                                begin + panel + 1,
                                panel + 1,
                            )
                    if write_final:
                        load_value(cache, values, v_ready, v_release, page, panel, 4)
                        load_value(cache, values, v_ready, v_release, page, panel, 5)
                        load_value(cache, values, v_ready, v_release, page, panel, 6)
                        load_value(cache, values, v_ready, v_release, page, panel, 7)
                    else:
                        load_value(cache, values, v_ready, v_release, page, panel, 2)
                        load_value(cache, values, v_ready, v_release, page, panel, 3)

            if tid < compute:
                score = T.alloc_fragment((rows, tokens), "float32")
                lane_sum = T.alloc_fragment((rows, 8), "float32")
                packed_prob = T.alloc_fragment((rows, tokens), dtype)
                T.annotate_layout({lane_sum: lane_layout, packed_prob: prob_layout})
                T.clear(lane_sum)
                peak = T.alloc_fragment((rows,), "float32")
                tile_peak = T.alloc_fragment((rows,), "float32")
                keep = T.alloc_fragment((rows,), "float32")
                denom = T.alloc_fragment((rows,), "float32")
                out_first = T.alloc_fragment((rows, slab), "float32")
                out_second = T.alloc_fragment((rows, slab), "float32")
                out_third = T.alloc_fragment((rows, slab), "float32")
                out_fourth = T.alloc_fragment((rows, slab), "float32")
                T.clear(out_first)
                T.clear(out_second)
                T.clear(out_third)
                T.clear(out_fourth)
                if write_final:
                    out_fifth = T.alloc_fragment((rows, slab), "float32")
                    out_sixth = T.alloc_fragment((rows, slab), "float32")
                    out_seventh = T.alloc_fragment((rows, slab), "float32")
                    out_eighth = T.alloc_fragment((rows, slab), "float32")
                    T.clear(out_fifth)
                    T.clear(out_sixth)
                    T.clear(out_seventh)
                    T.clear(out_eighth)
                T.clear(denom)
                T.fill(peak, -T.infinity("float32"))
                T.barrier_wait(q_ready, 0)
                for panel in T.serial(panels):
                    page_index = begin + panel
                    bank = panel % 2
                    T.barrier_wait(prefix_ready[bank], panel // 2 % 2)
                    T.gemm(
                        q_rope,
                        positions[bank, :, :],
                        score,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                        wg_wait=-1,
                    )
                    if segmented_keys:
                        consume_key_segment(q_latent, keys, score, k_ready, k_release, panel, 0)
                        consume_key_segment(q_latent, keys, score, k_ready, k_release, panel, 1)
                    else:
                        T.barrier_wait(k_ready[bank], panel // 2 % 2)
                        T.gemm(
                            q_latent,
                            keys,
                            score,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.barrier_arrive(k_release[bank])
                    if scale <= 0:
                        for row, token in T.Parallel(rows, tokens):
                            score[row, token] *= scale2
                    if (page_index + 1) * tokens > visible:
                        for row, token in T.Parallel(rows, tokens):
                            if page_index * tokens + token >= visible:
                                score[row, token] = -T.infinity("float32")
                    T.reduce_max(score, tile_peak, dim=1)
                    for row in T.Parallel(rows):
                        page_peak = tile_peak[row] * scale2 if scale > 0 else tile_peak[row]
                        next_peak = T.max(peak[row], page_peak)
                        keep[row] = T.exp2(peak[row] - next_peak)
                        peak[row] = next_peak
                    for row, lane in T.Parallel(rows, 8):
                        for chunk in T.unroll(tokens // 32):
                            for pack in T.vectorized(4):
                                token = chunk * 32 + pack * 8 + lane
                                if scale > 0:
                                    score[row, token] = T.exp2(
                                        score[row, token] * scale2 - peak[row]
                                    )
                                else:
                                    score[row, token] = T.exp2(score[row, token] - peak[row])
                                packed_prob[row, token] = T.cast(score[row, token], dtype)
                    T.copy(packed_prob, prob[0, :, :])
                    T.barrier_arrive(prob_ready)
                    for row, lane in T.Parallel(rows, 8):
                        if keep[row] != T.float32(1):
                            for chunk in T.unroll(slab // 32):
                                for pack in T.vectorized(4):
                                    col = chunk * 32 + pack * 8 + lane
                                    out_first[row, col] *= keep[row]
                                    out_second[row, col] *= keep[row]
                                    out_third[row, col] *= keep[row]
                                    out_fourth[row, col] *= keep[row]
                                    if write_final:
                                        out_fifth[row, col] *= keep[row]
                                        out_sixth[row, col] *= keep[row]
                                        out_seventh[row, col] *= keep[row]
                                        out_eighth[row, col] *= keep[row]
                    T.barrier_wait(prob_ready, panel % 2)
                    for row, lane in T.Parallel(rows, 8):
                        local_sum = T.alloc_var("float32", 0)
                        for group in T.unroll(tokens // 8):
                            local_sum += score[row, group * 8 + lane]
                        lane_sum[row, lane] = lane_sum[row, lane] * keep[row] + local_sum
                    consume_value(
                        values,
                        prob[0, :, :],
                        out_first,
                        v_ready,
                        v_release,
                        tail_ready,
                        page_index,
                        length,
                        0,
                    )
                    consume_value(
                        values,
                        prob[0, :, :],
                        out_second,
                        v_ready,
                        v_release,
                        tail_ready,
                        page_index,
                        length,
                        1,
                    )
                    consume_value(
                        values,
                        prob[0, :, :],
                        out_third,
                        v_ready,
                        v_release,
                        tail_ready,
                        page_index,
                        length,
                        2,
                    )
                    consume_value(
                        values,
                        prob[0, :, :],
                        out_fourth,
                        v_ready,
                        v_release,
                        tail_ready,
                        page_index,
                        length,
                        3,
                    )
                    if write_final:
                        consume_value(
                            values,
                            prob[0, :, :],
                            out_fifth,
                            v_ready,
                            v_release,
                            tail_ready,
                            page_index,
                            length,
                            4,
                        )
                        consume_value(
                            values,
                            prob[0, :, :],
                            out_sixth,
                            v_ready,
                            v_release,
                            tail_ready,
                            page_index,
                            length,
                            5,
                        )
                        consume_value(
                            values,
                            prob[0, :, :],
                            out_seventh,
                            v_ready,
                            v_release,
                            tail_ready,
                            page_index,
                            length,
                            6,
                        )
                        consume_value(
                            values,
                            prob[0, :, :],
                            out_eighth,
                            v_ready,
                            v_release,
                            tail_ready,
                            page_index,
                            length,
                            7,
                        )
                    T.barrier_wait(v_release[1], 1)
                T.reduce_sum(lane_sum, denom, dim=1)
                for row in T.Parallel(rows):
                    base2_lse = peak[row] + T.log2(denom[row])
                    if use_tail and is_tail:
                        tail_lse[flat_tile - whole_tiles, 0, split, row] = base2_lse
                    elif write_final:
                        lse[request, head + row, query] = base2_lse / LOG2E
                    else:
                        lse[request, query, split, head + row] = base2_lse
                    denom[row] = T.float32(1) / denom[row]
                if use_tail and is_tail:
                    scratch = flat_tile - whole_tiles
                    write_value(out_first, denom, tail_partial, scratch, 0, split, 0, 0)
                    write_value(out_second, denom, tail_partial, scratch, 0, split, 0, 1)
                    write_value(out_third, denom, tail_partial, scratch, 0, split, 0, 2)
                    write_value(out_fourth, denom, tail_partial, scratch, 0, split, 0, 3)
                    write_value(out_fifth, denom, tail_partial, scratch, 0, split, 0, 4)
                    write_value(out_sixth, denom, tail_partial, scratch, 0, split, 0, 5)
                    write_value(out_seventh, denom, tail_partial, scratch, 0, split, 0, 6)
                    write_value(out_eighth, denom, tail_partial, scratch, 0, split, 0, 7)
                else:
                    write_value(out_first, denom, partial, request, query, split, head, 0)
                    write_value(out_second, denom, partial, request, query, split, head, 1)
                    write_value(out_third, denom, partial, request, query, split, head, 2)
                    write_value(out_fourth, denom, partial, request, query, split, head, 3)
                    if write_final:
                        write_value(out_fifth, denom, partial, request, query, split, head, 4)
                        write_value(out_sixth, denom, partial, request, query, split, head, 5)
                        write_value(out_seventh, denom, partial, request, query, split, head, 6)
                        write_value(out_eighth, denom, partial, request, query, split, head, 7)
        elif write_final and not (use_tail and is_tail):
            for row, channel in T.Parallel(rows, 512):
                partial[request, query, split, head + row, channel] = 0
            for row in T.Parallel(rows):
                lse[request, head + row, query] = -T.infinity("float32")

    pass_configs = {
        "tl.disable_warp_specialized": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.disable_thread_storage_sync": True,
        "tl.disable_safe_memory_legalize": True,
        "tl.enable_fast_math": True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
    }
    pages = T.dynamic("pages")
    if use_tail:

        @T.prim_func
        def main_tail(
            q: T.Tensor((batch_size, sq, heads, 576), dtype),
            cache: T.Tensor((pages, tokens, 576), dtype),
            table: T.Tensor((batch_size, width), "int32"),
            lengths: T.Tensor((batch_size,), "int32"),
            output: T.Tensor((batch_size, sq, 1, heads, 512), dtype),
            lse: T.Tensor((batch_size, heads, sq), "float32"),
            partial: T.Tensor((tail_tiles, 1, splits, rows, 512), "float32"),
            partial_lse: T.Tensor((tail_tiles, 1, splits, rows), "float32"),
        ):
            with T.Kernel(whole_tiles + tail_tiles * splits, threads=compute + 128) as task:
                attend_block(q, cache, table, lengths, output, lse, partial, partial_lse, task, 0)

        return tilelang.compile(main_tail, out_idx=[], target="musa", pass_configs=pass_configs)

    batch = T.dynamic("batch")
    lse_shape = (batch, heads, sq) if write_final else (batch, sq, splits, heads)
    output_dtype = dtype if write_final else "float32"

    @T.prim_func
    def main(
        q: T.Tensor((batch, sq, heads, 576), dtype),
        cache: T.Tensor((pages, tokens, 576), dtype),
        table: T.Tensor((batch, width), "int32"),
        lengths: T.Tensor((batch,), "int32"),
        partial: T.Tensor((batch, sq, splits, heads, 512), output_dtype),
        lse: T.Tensor(lse_shape, "float32"),
    ):
        with T.Kernel(row_tiles * sq * splits, batch, threads=compute + 128) as (tile, request):
            attend_block(q, cache, table, lengths, partial, lse, partial, lse, tile, request)

    return tilelang.compile(main, out_idx=[], target="musa", pass_configs=pass_configs)


@functools.lru_cache(maxsize=64)
def paged_sqmma_grouped_merge(heads, sq, width, pages_per_split, dtype, causal):
    """Merge a small number of splits across every channel for a group of heads."""
    rows = 16
    head_tiles = heads // rows
    splits = tilelang.cdiv(width, pages_per_split)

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
            with T.Kernel(sq * head_tiles, batch, threads=256) as (tile, request):
                head = tile % head_tiles * rows
                query = tile // head_tiles
                visible = lengths[request] - (sq - query - 1 if causal else 0)
                live = T.ceildiv(T.max(visible, 0), pages_per_split * 64)
                weights = T.alloc_fragment((rows, splits), "float32")
                peak = T.alloc_fragment((rows,), "float32")
                denom = T.alloc_fragment((rows,), "float32")
                accum = T.alloc_fragment((rows, 512), "float32")
                for row, split in T.Parallel(rows, splits):
                    weights[row, split] = T.if_then_else(
                        split < live, lse[request, query, split, head + row], -T.infinity("float32")
                    )
                T.reduce_max(weights, peak, dim=1)
                for row, split in T.Parallel(rows, splits):
                    weights[row, split] = T.if_then_else(
                        split < live, T.exp2(weights[row, split] - peak[row]), 0.0
                    )
                T.reduce_sum(weights, denom, dim=1)
                T.clear(accum)
                for split in T.unroll(splits):
                    if split < live:
                        for row, col in T.Parallel(rows, 512):
                            accum[row, col] += (
                                weights[row, split]
                                * partial[request, query, split, head + row, col]
                            )
                for row, col in T.Parallel(rows, 512):
                    output[request, query, head + row, col] = T.if_then_else(
                        live > 0, accum[row, col] / denom[row], 0.0
                    )
                for row in T.Parallel(rows):
                    output_lse[request, head + row, query] = (
                        peak[row] + T.log2(denom[row])
                    ) / LOG2E

        return main

    return build()


@functools.lru_cache(maxsize=64)
def paged_sqmma_warp_merge(heads, sq, width, pages_per_split, dtype, causal, tail_plan=None):
    """Merge one head row per warp, reading four adjacent FP32 channels per lane."""
    lanes = 32
    rows = 8
    channels = 512
    pack = 4
    packs_per_lane = channels // (lanes * pack)
    head_tiles = heads // rows
    splits = tilelang.cdiv(width, pages_per_split)
    is_tail = tail_plan is not None
    if is_tail:
        batch_size, whole_tiles, tail_tiles = tail_plan
    tile_rows = 64
    head_blocks = heads // tile_rows
    tiles_per_request = head_blocks * sq
    if splits > lanes:
        return paged_sqmma_grouped_merge(heads, sq, width, pages_per_split, dtype, causal)

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_fast_math": True})
    def build():
        batch = batch_size if is_tail else T.dynamic("batch")
        workspace_rows = tile_rows if is_tail else heads
        workspace_queries = 1 if is_tail else sq
        workspace_tiles = tail_tiles if is_tail else batch
        grid_x = tail_tiles if is_tail else sq * head_tiles
        grid_y = tile_rows // rows if is_tail else batch

        @T.prim_func
        def main(
            partial: T.Tensor(
                (workspace_tiles, workspace_queries, splits, workspace_rows, channels), "float32"
            ),
            lse: T.Tensor((workspace_tiles, workspace_queries, splits, workspace_rows), "float32"),
            lengths: T.Tensor((batch,), "int32"),
            output: T.Tensor((batch, sq, heads, channels), dtype),
            output_lse: T.Tensor((batch, heads, sq), "float32"),
        ):
            with T.Kernel(grid_x, grid_y, threads=rows * lanes) as (tile, group):
                thread = T.get_thread_binding()
                lane = thread % lanes
                if is_tail:
                    flat_tile = whole_tiles + tile
                    request = flat_tile // tiles_per_request
                    workspace_row = group * rows + thread // lanes
                    head = flat_tile % head_blocks * tile_rows + workspace_row
                    query = flat_tile % tiles_per_request // head_blocks
                    workspace_tile = tile
                    workspace_query = 0
                else:
                    request = group
                    head = tile % head_tiles * rows + thread // lanes
                    query = tile // head_tiles
                    workspace_tile = request
                    workspace_query = query
                    workspace_row = head
                visible = lengths[request] - (sq - query - 1 if causal else 0)
                live = T.ceildiv(T.max(visible, 0), pages_per_split * 64)
                local_lse = T.alloc_var("float32", -T.infinity("float32"))
                if lane < live:
                    local_lse = lse[workspace_tile, workspace_query, lane, workspace_row]
                peak = T.alloc_var("float32", local_lse)
                for hop in T.unroll(5):
                    peak = T.max(peak, T.shfl_xor(peak, 16 >> hop, lanes))
                mass = T.alloc_var("float32", 0.0)
                if lane < live:
                    mass = T.exp2(local_lse - peak)
                total = T.alloc_var("float32", mass)
                for hop in T.unroll(5):
                    total = total + T.shfl_xor(total, 16 >> hop, lanes)
                if lane == 0:
                    output_lse[request, head, query] = (peak + T.log2(total)) / LOG2E
                normalized = T.alloc_var("float32", 0.0)
                if lane < live:
                    normalized = mass / total
                accum = T.alloc_local((packs_per_lane, pack), "float32")
                T.clear(accum)
                for split in T.serial(live):
                    alpha = T.shfl_sync(normalized, split, lanes)
                    for stripe in T.unroll(packs_per_lane):
                        for component in T.vectorized(pack):
                            col = (stripe * lanes + lane) * pack + component
                            value = partial[
                                workspace_tile, workspace_query, split, workspace_row, col
                            ]
                            accum[stripe, component] += alpha * value
                for stripe in T.unroll(packs_per_lane):
                    for component in T.vectorized(pack):
                        col = (stripe * lanes + lane) * pack + component
                        output[request, query, head, col] = accum[stripe, component]

        return main

    return build()
