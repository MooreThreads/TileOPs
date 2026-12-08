"""MUSA NSA top-k builder with explicit shared-memory sorting layouts."""

import math
from collections.abc import Callable

import tilelang
from tilelang import language as T

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import LOG2E, WARP_LANES


@target_cache(maxsize=32)
@tilelang.jit(out_idx=[-1], target="musa")
def _compile_nsa_topk_pool(
    threads: int,
    seq_num: int,
    c_seq_len: int,
    heads: int,
    dim: int,
    chunk_num: int,
    group: int,
    scale: float,
    selected_block_num: int,
    bs: int,
    dtype: str,
    accum_dtype: str,
) -> Callable:
    """Select blocks per token, applying LSE masks only after a zero-start MMA."""
    head_kv = heads // group

    @T.macro
    def dot_tile(q_shared, k_shared, scores, k_cmp, kv_head, first, count):
        for col, feature in T.Parallel(bs, dim):
            k_shared[col, feature] = T.if_then_else(
                col < count, k_cmp[first + col, kv_head, feature], T.Cast(dtype, 0)
            )
        T.gemm(
            q_shared,
            k_shared,
            scores,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=True,
        )

    @T.macro
    def odd_even_sort(indices, values):
        for _ in T.serial(bs * 2):
            for lane in T.Parallel(bs):
                val_left = values[lane * 2]
                val_right = values[lane * 2 + 1]
                id_left = indices[lane * 2]
                id_right = indices[lane * 2 + 1]
                swap = val_left < val_right or (val_left == val_right and id_left < id_right)
                values[lane * 2] = T.if_then_else(swap, val_right, val_left)
                values[lane * 2 + 1] = T.if_then_else(swap, val_left, val_right)
                indices[lane * 2] = T.if_then_else(swap, id_right, id_left)
                indices[lane * 2 + 1] = T.if_then_else(swap, id_left, id_right)
            T.sync_threads()
            for lane in T.Parallel(bs):
                right = T.min(lane * 2 + 2, bs * 2 - 1)
                val_left = values[lane * 2 + 1]
                val_right = values[right]
                id_left = indices[lane * 2 + 1]
                id_right = indices[right]
                swap = val_left < val_right or (val_left == val_right and id_left < id_right)
                values[lane * 2 + 1] = T.if_then_else(swap, val_right, val_left)
                values[right] = T.if_then_else(swap, val_left, val_right)
                indices[lane * 2 + 1] = T.if_then_else(swap, id_right, id_left)
                indices[right] = T.if_then_else(swap, id_left, id_right)
            T.sync_threads()

    @T.prim_func
    def _parallel_nsa_topk_varlen_main(
        q: T.Tensor((c_seq_len, heads, dim), dtype),
        k_cmp: T.Tensor((chunk_num, head_kv, dim), dtype),
        offsets: T.Tensor((seq_num + 1,), T.int32),
        chunk_offsets: T.Tensor((seq_num + 1,), T.int32),
        token_indices: T.Tensor((c_seq_len, 2), T.int32),
        block_indices: T.Tensor((c_seq_len, head_kv, selected_block_num), T.int32),
    ):
        with T.Kernel(c_seq_len, head_kv, threads=threads) as (token, kv_head):
            q_shared = T.alloc_shared((group, dim), dtype)
            k_shared = T.alloc_shared((bs, dim), dtype)
            scores = T.alloc_fragment((group, bs), accum_dtype)
            row_max = T.alloc_fragment((group,), accum_dtype)
            prev_max = T.alloc_fragment((group,), accum_dtype)
            row_sum = T.alloc_fragment((group,), accum_dtype)
            tile_sum = T.alloc_fragment((group,), accum_dtype)
            b_lse = T.alloc_fragment((group,), accum_dtype)
            b_i_current = T.alloc_fragment((bs,), accum_dtype)
            pool_scores_s = T.alloc_shared((bs * 2,), accum_dtype)
            pool_indices_s = T.alloc_shared((bs * 2,), T.int32)

            req = token_indices[token, 0]
            i_t = token_indices[token, 1]
            bos = offsets[req]
            boc = chunk_offsets[req]
            closed = (i_t + 1) // bs
            current = i_t // bs
            neg_inf = -T.infinity(accum_dtype)

            for head, feature in T.Parallel(group, dim):
                q_shared[head, feature] = T.Cast(
                    dtype,
                    T.Cast(accum_dtype, q[bos + i_t, kv_head * group + head, feature]) * scale,
                )

            T.fill(row_max, neg_inf)
            T.clear(row_sum)
            for tile in T.serial(T.ceildiv(closed, bs)):
                start = tile * bs
                count = T.min(bs, closed - start)
                dot_tile(q_shared, k_shared, scores, k_cmp, kv_head, boc + start, count)
                for head, col in T.Parallel(group, bs):
                    scores[head, col] = T.if_then_else(col < count, scores[head, col], neg_inf)
                T.copy(row_max, prev_max)
                T.reduce_max(scores, row_max, dim=1, clear=False)
                for head, col in T.Parallel(group, bs):
                    scores[head, col] = T.if_then_else(
                        col < count, T.exp2((scores[head, col] - row_max[head]) * LOG2E), 0.0
                    )
                T.reduce_sum(scores, tile_sum, dim=1)
                for head in T.Parallel(group):
                    row_sum[head] = tile_sum[head] + T.if_then_else(
                        prev_max[head] > neg_inf,
                        row_sum[head] * T.exp2((prev_max[head] - row_max[head]) * LOG2E),
                        0.0,
                    )

            for head in T.Parallel(group):
                b_lse[head] = T.if_then_else(
                    closed > 0, row_max[head] + T.log2(row_sum[head]) / LOG2E, 0.0
                )

            T.fill(pool_scores_s, neg_inf)
            T.clear(pool_indices_s)
            for i_tk in T.serial(T.ceildiv(current + 1, bs)):
                start = i_tk * bs
                count = T.min(bs, current + 1 - start)
                dot_tile(q_shared, k_shared, scores, k_cmp, kv_head, boc + start, count)
                for head, col in T.Parallel(group, bs):
                    block = start + col
                    priority = block == 0 or block == current - 1 or block == current
                    scores[head, col] = T.if_then_else(
                        priority,
                        1.0,
                        T.if_then_else(
                            block < current,
                            T.exp2((scores[head, col] - b_lse[head]) * LOG2E),
                            0.0,
                        ),
                    )
                T.reduce_sum(scores, b_i_current, dim=0)
                for col in T.Parallel(bs):
                    pool_scores_s[bs + col] = T.if_then_else(col < count, b_i_current[col], neg_inf)
                    pool_indices_s[bs + col] = T.if_then_else(col < count, start + col + 1, 0)

                T.sync_threads()
                odd_even_sort(pool_indices_s, pool_scores_s)

            for slot in T.Parallel(selected_block_num):
                block_indices[token, kv_head, slot] = pool_indices_s[slot] - 1

    return _parallel_nsa_topk_varlen_main


@target_cache(maxsize=32)
def _nsa_topk_varlen_kernel(
    seq_num: int,
    c_seq_len: int,
    heads: int,
    dim: int,
    chunk_num: int,
    group: int,
    scale: float,
    selected_block_num: int,
    block_n: int,
    bs: int,
    tile_rows: int,
    dtype: str,
    accum_dtype: str,
    infer_shared_layout: bool = False,
) -> Callable:
    """Build the selection kernel for one call shape.

    A CTA takes ``block_t`` tokens of one compressed block of one request and one KV head:
    every token of a block has the same candidates, the chunks of its request up to that
    block. It stages their ``group`` query heads, scaled in the input dtype as FLA does, as
    one K-major tile and streams the request's compressed keys in ``block_n``-chunk tiles
    twice: pass 1 keeps each row's online log-sum-exp over the closed chunks, pass 2 sums
    the open chunks' probabilities over the group in registers into one importance row per
    token. Each warp then sorts whole rows best first, ties to the lower chunk id, and
    writes the first ``selected_block_num`` ids, -1 past the candidates.
    """
    head_kv = heads // group
    # The fewest tokens whose rows fill whole WGMMA row tiles.
    block_t = tile_rows // math.gcd(group, tile_rows)
    rows = block_t * group
    policy = T.GemmWarpPolicy.FullCol if rows > 32 and rows % 32 else T.GemmWarpPolicy.FullRow
    block_n = min(block_n, max(WARP_LANES, bs))
    split = (bs + block_t - 1) // block_t
    threads = 128
    warps = threads // WARP_LANES
    # A warp takes whole rows; with fewer rows than warps the spare warps take none.
    rows_per_warp = max(1, block_t // warps)
    # The deepest candidate window: every chunk of the longest request.
    # Each request contains at most the packed input's total token count.
    max_chunks = min(chunk_num, tilelang.cdiv(c_seq_len, bs))
    n_max = tilelang.cdiv(max_chunks, block_n) * block_n
    search = max(1, seq_num.bit_length())

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            # Each selected slot has one writer: the sort gives every candidate one rank.
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
    )
    def _nsa_topk_varlen_func():
        widths = [1]
        while WARP_LANES * widths[-1] < n_max:
            widths.append(widths[-1] * 2)
        slots = widths[-1]
        # (exclusive floor, slots per lane) of the sort width each candidate count selects.
        bands = [(0 if i == 0 else WARP_LANES * widths[i - 1], w) for i, w in enumerate(widths)]
        neg_inf = -T.infinity(accum_dtype)

        def sort_slots(count):
            # Only the narrow SM89 route needs bounded sorting IR for wide windows.
            if tile_rows == 16:
                with T.serial(count) as slot:
                    yield slot
            else:
                yield from range(count)

        def bitonic(slots_per_lane, vals, keys, lane, tv, tk, flag):
            """Sort 32 * slots_per_lane (importance, id) pairs best first in one warp.

            Element i lives in lane i % 32, slot i // 32. Stage k merges runs of length k with
            strides k / 2 ... 1: a stride under 32 pairs lanes through a shuffle, a wider one
            pairs slots inside the lane. Every operand is staged in a scratch local before a
            slot is overwritten. The narrow SM89 route uses serial slot loops to bound generated IR;
            other routes retain unrolled comparisons. Stage and merge-stride loops are serial.
            """
            levels = (WARP_LANES * slots_per_lane).bit_length() - 1
            with T.serial(levels) as level:
                k = 2 << level
                with T.serial(level + 1) as down:
                    stride_log = level - down
                    with T.If(stride_log < 5):
                        with T.Then():
                            j = 1 << stride_log
                            for e in sort_slots(slots_per_lane):
                                descending = ((e * WARP_LANES + lane) & k) == 0
                                T.buffer_store(tv, T.shfl_xor(vals[e], j), [0])
                                T.buffer_store(tk, T.shfl_xor(keys[e], j), [0])
                                other_better = T.Or(
                                    tv[0] > vals[e], T.And(tv[0] == vals[e], tk[0] < keys[e])
                                )
                                lower = (lane & j) == 0
                                T.buffer_store(
                                    flag,
                                    T.Cast("int32", other_better == (lower == descending)),
                                    [0],
                                )
                                T.buffer_store(
                                    vals, T.if_then_else(flag[0] != 0, tv[0], vals[e]), [e]
                                )
                                T.buffer_store(
                                    keys, T.if_then_else(flag[0] != 0, tk[0], keys[e]), [e]
                                )
                        with T.Else():
                            for wide in range(5, levels):
                                slot_stride = 1 << (wide - 5)
                                with (
                                    T.If(stride_log == wide),
                                    T.Then(),
                                ):
                                    for pair in sort_slots(slots_per_lane // 2):
                                        e = (pair // slot_stride) * (
                                            2 * slot_stride
                                        ) + pair % slot_stride
                                        f = e + slot_stride
                                        descending = ((e * WARP_LANES + lane) & k) == 0
                                        T.buffer_store(tv, vals[e], [0])
                                        T.buffer_store(tk, keys[e], [0])
                                        T.buffer_store(tv, vals[f], [1])
                                        T.buffer_store(tk, keys[f], [1])
                                        second_better = T.Or(
                                            tv[1] > tv[0], T.And(tv[1] == tv[0], tk[1] < tk[0])
                                        )
                                        T.buffer_store(
                                            flag, T.Cast("int32", second_better == descending), [0]
                                        )
                                        T.buffer_store(
                                            vals, T.if_then_else(flag[0] != 0, tv[1], tv[0]), [e]
                                        )
                                        T.buffer_store(
                                            keys, T.if_then_else(flag[0] != 0, tk[1], tk[0]), [e]
                                        )
                                        T.buffer_store(
                                            vals, T.if_then_else(flag[0] != 0, tv[0], tv[1]), [f]
                                        )
                                        T.buffer_store(
                                            keys, T.if_then_else(flag[0] != 0, tk[0], tk[1]), [f]
                                        )

        def select_row(t, n_cand, tok0, h, imp_s, vals, keys, lane, tv, tk, flag, block_indices):
            """Sort row t at the narrowest width holding n_cand and write its first ids."""
            for floor, width in bands:
                with T.If(T.And(n_cand > floor, n_cand <= WARP_LANES * width)), T.Then():
                    for e in range(width):
                        i = e * WARP_LANES + lane
                        T.buffer_store(vals, T.if_then_else(i < n_cand, imp_s[t, i], neg_inf), [e])
                        T.buffer_store(keys, i, [e])
                    bitonic(width, vals, keys, lane, tv, tk, flag)
                    for e in range(width):
                        if e * WARP_LANES < selected_block_num:
                            p = e * WARP_LANES + lane
                            with T.If(p < selected_block_num), T.Then():
                                T.buffer_store(
                                    block_indices,
                                    T.if_then_else(p < n_cand, keys[e], -1),
                                    [tok0 + t, h, p],
                                )

                    # The requested output may be wider than this row's sorting band.
                    for e in range(width, tilelang.cdiv(selected_block_num, WARP_LANES)):
                        p = e * WARP_LANES + lane
                        with T.If(p < selected_block_num), T.Then():
                            T.buffer_store(block_indices, -1, [tok0 + t, h, p])

        @T.prim_func
        def _nsa_topk_varlen_main(
            q: T.Tensor((c_seq_len, heads, dim), dtype),
            k_cmp: T.Tensor((chunk_num, head_kv, dim), dtype),
            offsets: T.Tensor((seq_num + 1,), T.int32),
            chunk_offsets: T.Tensor((seq_num + 1,), T.int32),
            token_indices: T.Tensor((c_seq_len, 2), T.int32),
            block_indices: T.Tensor((c_seq_len, head_kv, selected_block_num), T.int32),
        ):
            with T.Kernel(chunk_num * split, head_kv, threads=threads) as (bx, by):
                q_s = T.alloc_shared([rows, dim], dtype)
                k_s = T.alloc_shared([block_n, dim], dtype)
                imp_s = T.alloc_shared([block_t, n_max], accum_dtype)
                s_f = T.alloc_fragment([rows, block_n], accum_dtype)
                p3 = T.alloc_fragment([block_t, group, block_n], accum_dtype)
                imp_f = T.alloc_fragment([block_t, block_n], accum_dtype)
                m_f = T.alloc_fragment([rows], accum_dtype)
                m_prev = T.alloc_fragment([rows], accum_dtype)
                l_f = T.alloc_fragment([rows], accum_dtype)
                t_sum = T.alloc_fragment([rows], accum_dtype)
                vals = T.alloc_local([slots], accum_dtype)
                keys = T.alloc_local([slots], T.int32)
                tv = T.alloc_local([2], accum_dtype)
                tk = T.alloc_local([2], T.int32)
                flag = T.alloc_local([1], T.int32)
                # Both WGMMA operands are K-major tiles with the 128-byte swizzle.
                if not infer_shared_layout:
                    T.annotate_layout(
                        {
                            q_s: tilelang.layout.make_swizzled_layout(q_s),
                            k_s: tilelang.layout.make_swizzled_layout(k_s),
                        }
                    )
                tx = T.get_thread_binding()
                lane = tx % WARP_LANES
                warp = tx // WARP_LANES

                chunk = bx // split
                sub = bx % split
                h = by

                # The request holding this chunk: the last one starting at or before it.
                lo = T.alloc_var(T.int32, init=0)
                hi = T.alloc_var(T.int32, init=seq_num - 1)
                for _ in T.serial(search):
                    mid = (lo + hi + 1) // 2
                    if chunk_offsets[mid] <= chunk:
                        lo = mid
                    else:
                        hi = mid - 1
                bos = offsets[lo]
                eos = offsets[lo + 1]
                boc = chunk_offsets[lo]
                cur = chunk - boc
                tok0 = bos + cur * bs + sub * block_t
                ntok = T.min(T.min(eos - tok0, block_t), bs - sub * block_t)
                n_cand = cur + 1
                n_tiles = T.ceildiv(n_cand, block_n)

                if ntok > 0:
                    for r, d in T.Parallel(rows, dim):
                        src = T.min(tok0 + r // group, c_seq_len - 1)
                        q_s[r, d] = T.Cast(
                            dtype, T.Cast(accum_dtype, q[src, h * group + r % group, d]) * scale
                        )

                    # Pass 1: online log-sum-exp over the closed chunks of each (token, head) row.
                    T.fill(m_f, neg_inf)
                    T.fill(l_f, 0.0)
                    for it in T.serial(n_tiles):
                        n0 = it * block_n
                        for n, d in T.Parallel(block_n, dim):
                            k_s[n, d] = T.if_then_else(
                                n0 + n < n_cand,
                                k_cmp[T.min(boc + n0 + n, chunk_num - 1), h, d],
                                T.Cast(dtype, 0),
                            )
                        T.clear(s_f)
                        T.gemm(
                            q_s,
                            k_s,
                            s_f,
                            transpose_B=True,
                            policy=policy,
                        )
                        for r, n in T.Parallel(rows, block_n):
                            closed = (cur * bs + sub * block_t + r // group + 1) // bs
                            s_f[r, n] = T.if_then_else(n0 + n < closed, s_f[r, n], neg_inf)
                        T.copy(m_f, m_prev)
                        T.reduce_max(s_f, m_f, dim=1, clear=False)
                        for r, n in T.Parallel(rows, block_n):
                            s_f[r, n] = T.if_then_else(
                                s_f[r, n] > neg_inf, T.exp2((s_f[r, n] - m_f[r]) * LOG2E), 0.0
                            )
                        T.reduce_sum(s_f, t_sum, dim=1)
                        for r in T.Parallel(rows):
                            l_f[r] = (
                                T.if_then_else(
                                    m_prev[r] > neg_inf,
                                    l_f[r] * T.exp2((m_prev[r] - m_f[r]) * LOG2E),
                                    0.0,
                                )
                                + t_sum[r]
                            )
                    for r in T.Parallel(rows):
                        m_f[r] = T.if_then_else(l_f[r] > 0, m_f[r] + T.log2(l_f[r]) / LOG2E, 0.0)

                    # Pass 2: probabilities of the open chunks, summed over the group in registers.
                    for it in T.serial(n_tiles):
                        n0 = it * block_n
                        for n, d in T.Parallel(block_n, dim):
                            k_s[n, d] = T.if_then_else(
                                n0 + n < n_cand,
                                k_cmp[T.min(boc + n0 + n, chunk_num - 1), h, d],
                                T.Cast(dtype, 0),
                            )
                        T.clear(s_f)
                        T.gemm(
                            q_s,
                            k_s,
                            s_f,
                            transpose_B=True,
                            policy=policy,
                        )
                        for t, g, n in T.Parallel(block_t, group, block_n):
                            p3[t, g, n] = T.if_then_else(
                                n0 + n < cur,
                                T.exp2((s_f[t * group + g, n] - m_f[t * group + g]) * LOG2E),
                                0.0,
                            )
                        T.reduce_sum(p3, imp_f, dim=1)
                        for t, n in T.Parallel(block_t, block_n):
                            idx = n0 + n
                            # The first, previous and current blocks score one per query head.
                            priority = (idx == 0) or (idx == cur - 1) or (idx == cur)
                            imp_s[t, idx] = T.if_then_else(
                                idx <= cur,
                                T.if_then_else(priority, T.Cast(accum_dtype, group), imp_f[t, n]),
                                neg_inf,
                            )

                    for rr in T.serial(rows_per_warp):
                        t = warp * rows_per_warp + rr
                        if t < ntok:
                            select_row(
                                t,
                                n_cand,
                                tok0,
                                h,
                                imp_s,
                                vals,
                                keys,
                                lane,
                                tv,
                                tk,
                                flag,
                                block_indices,
                            )

        return _nsa_topk_varlen_main

    return _nsa_topk_varlen_func()
