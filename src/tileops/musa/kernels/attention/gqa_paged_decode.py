"""MUSA paged attention builders with shared probability tiles."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.attention.gqa.paged import _softmax_scale
from tileops._kernels.attention.mha.decode_paged import _make_tile_steps, _tail_block_n


@functools.lru_cache(maxsize=32)
def gqa_decode_no_split_paged_kernel(
    batch,
    heads,
    heads_kv,
    seqlen_q,
    seqlen_kv,
    dim,
    page_size,
    max_pages_per_req,
    is_causal,
    sm_scale,
    softcap,
    dtype,
    shared_probabilities=False,
):
    accum_dtype = "float"
    group = heads // heads_kv
    rows = seqlen_q * group

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _func(block_M, block_N, num_stages, threads):
        shape_q = [batch, seqlen_q, heads, dim]
        shape_kv = [seqlen_kv, heads_kv, dim]
        tail_n = _tail_block_n(block_N)
        load_q, scan_keys, visible_end = _make_tile_steps(
            block_M,
            block_N,
            num_stages,
            dim,
            dtype,
            page_size,
            group,
            seqlen_q,
            is_causal,
            sm_scale,
            softcap,
        )

        @T.prim_func
        def gqa_decode_no_split(
            Q: T.Tensor(shape_q, dtype),
            K: T.Tensor(shape_kv, dtype),
            V: T.Tensor(shape_kv, dtype),
            real_seqlen_kv: T.Tensor([batch], T.int32),
            block_table: T.Tensor([batch, max_pages_per_req], T.int32),
            Output: T.Tensor(shape_q, dtype),
        ):
            with T.Kernel(T.ceildiv(rows, block_M), heads_kv, batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                Q_shared = T.alloc_shared([block_M, dim], dtype)
                K_shared = T.alloc_shared([block_N, dim], dtype)
                V_shared = T.alloc_shared([block_N, dim], dtype)
                acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
                acc_s_cast = (
                    T.alloc_shared([block_M, block_N], dtype)
                    if shared_probabilities
                    else T.alloc_fragment([block_M, block_N], dtype)
                )
                K_tail = T.alloc_shared([tail_n, dim], dtype)
                V_tail = T.alloc_shared([tail_n, dim], dtype)
                acc_tail = T.alloc_fragment([block_M, tail_n], accum_dtype)
                acc_tail_cast = (
                    T.alloc_shared([block_M, tail_n], dtype)
                    if shared_probabilities
                    else T.alloc_fragment([block_M, tail_n], dtype)
                )
                acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
                scores_max = T.alloc_fragment([block_M], accum_dtype)
                scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
                scores_scale = T.alloc_fragment([block_M], accum_dtype)
                scores_sum = T.alloc_fragment([block_M], accum_dtype)
                logsum = T.alloc_fragment([block_M], accum_dtype)

                row0 = bx * block_M
                kv_len = real_seqlen_kv[bz]

                load_q(Q, Q_shared, bz, by, row0)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                loop_range = T.ceildiv(visible_end(row0, kv_len), block_N)
                scan_keys(
                    K, V, block_table, Q_shared, K_shared, V_shared, acc_s, acc_s_cast,
                    K_tail, V_tail, acc_tail, acc_tail_cast, acc_o, scores_max,
                    scores_max_prev, scores_scale, scores_sum, logsum,
                    bz, by, row0, kv_len, 0, loop_range,
                )  # fmt: skip
                for i, d in T.Parallel(block_M, dim):
                    if row0 + i < rows:
                        Output[bz, (row0 + i) // group, by * group + (row0 + i) % group, d] = (
                            T.if_then_else(logsum[i] == 0, 0, acc_o[i, d] / logsum[i])
                        )

        return gqa_decode_no_split

    return _func


@functools.lru_cache(maxsize=32)
def _gqa_decode_split_paged_kernel(
    batch,
    heads,
    heads_kv,
    seqlen_q,
    seqlen_kv,
    dim,
    page_size,
    max_pages_per_req,
    is_causal,
    sm_scale,
    softcap,
    dtype,
    shared_probabilities=False,
):
    accum_dtype = "float"
    group = heads // heads_kv
    rows = seqlen_q * group
    _, softmax_scale, _ = _softmax_scale(dim, sm_scale, softcap)

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _func(block_M, block_N, num_split, num_stages, threads):
        shape_q = [batch, seqlen_q, heads, dim]
        shape_kv = [seqlen_kv, heads_kv, dim]
        shape_lse = [batch, heads_kv, num_split, rows]
        part_shape = [batch, heads_kv, num_split, rows, dim]
        capacity = max_pages_per_req * page_size
        chunk_tiles = capacity // (num_split * block_N)
        capacity_tiles = tilelang.cdiv(capacity, block_N)
        tail_n = _tail_block_n(block_N)
        load_q, scan_keys, visible_end = _make_tile_steps(
            block_M,
            block_N,
            num_stages,
            dim,
            dtype,
            page_size,
            group,
            seqlen_q,
            is_causal,
            sm_scale,
            softcap,
        )

        @T.macro
        def _gqa_decode_split(
            Q: T.Tensor(shape_q, dtype),
            K: T.Tensor(shape_kv, dtype),
            V: T.Tensor(shape_kv, dtype),
            real_seqlen_kv: T.Tensor([batch], T.int32),
            block_table: T.Tensor([batch, max_pages_per_req], T.int32),
            glse: T.Tensor(shape_lse, accum_dtype),
            Output_partial: T.Tensor(part_shape, dtype),
        ):
            with T.Kernel(
                T.ceildiv(rows, block_M), heads_kv * batch, num_split, threads=threads
            ) as (bx, by, bz):
                Q_shared = T.alloc_shared([block_M, dim], dtype)
                K_shared = T.alloc_shared([block_N, dim], dtype)
                V_shared = T.alloc_shared([block_N, dim], dtype)
                acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
                acc_s_cast = (
                    T.alloc_shared([block_M, block_N], dtype)
                    if shared_probabilities
                    else T.alloc_fragment([block_M, block_N], dtype)
                )
                K_tail = T.alloc_shared([tail_n, dim], dtype)
                V_tail = T.alloc_shared([tail_n, dim], dtype)
                acc_tail = T.alloc_fragment([block_M, tail_n], accum_dtype)
                acc_tail_cast = (
                    T.alloc_shared([block_M, tail_n], dtype)
                    if shared_probabilities
                    else T.alloc_fragment([block_M, tail_n], dtype)
                )
                acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
                scores_max = T.alloc_fragment([block_M], accum_dtype)
                scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
                scores_scale = T.alloc_fragment([block_M], accum_dtype)
                scores_sum = T.alloc_fragment([block_M], accum_dtype)
                logsum = T.alloc_fragment([block_M], accum_dtype)
                row0 = bx * block_M
                kv_head = by % heads_kv
                bid = by // heads_kv
                sid = bz
                kv_len = real_seqlen_kv[bid]

                load_q(Q, Q_shared, bid, kv_head, row0)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                # Each split runs its tiles up to the last key a row of this block sees,
                # so a split past a short cache runs none.
                offset = sid * chunk_tiles
                blocks_in_split = T.if_then_else(
                    sid == num_split - 1, capacity_tiles - offset, chunk_tiles
                )
                loop_range = T.max(
                    0,
                    T.min(blocks_in_split, T.ceildiv(visible_end(row0, kv_len), block_N) - offset),
                )
                scan_keys(
                    K, V, block_table, Q_shared, K_shared, V_shared, acc_s, acc_s_cast,
                    K_tail, V_tail, acc_tail, acc_tail_cast, acc_o, scores_max,
                    scores_max_prev, scores_scale, scores_sum, logsum,
                    bid, kv_head, row0, kv_len, offset, loop_range,
                )  # fmt: skip
                for i, d in T.Parallel(block_M, dim):
                    acc_o[i, d] = T.if_then_else(logsum[i] == 0, 0, acc_o[i, d] / logsum[i])
                for i in T.Parallel(block_M):
                    # A row this split saw no key for weighs nothing in combine.
                    logsum_safe = T.if_then_else(logsum[i] == 0, 1, logsum[i])
                    logsum[i] = T.if_then_else(
                        logsum[i] == 0,
                        -T.infinity(accum_dtype),
                        T.log2(logsum_safe) + scores_max[i] * softmax_scale,
                    )
                for i in T.Parallel(block_M):
                    if row0 + i < rows:
                        glse[bid, kv_head, sid, row0 + i] = logsum[i]
                for i, d in T.Parallel(block_M, dim):
                    if row0 + i < rows:
                        Output_partial[bid, kv_head, sid, row0 + i, d] = acc_o[i, d]

        # Below this, no split of the row saw a key. A threshold, not an equality with -inf:
        # fast math folds comparisons with infinity away.
        no_key_lse = -1.0e30
        combine_threads = 128
        combine_width = tilelang.cdiv(dim, combine_threads) * combine_threads

        @T.macro
        def combine(
            glse: T.Tensor(shape_lse, accum_dtype),
            Output_partial: T.Tensor(part_shape, dtype),
            Output: T.Tensor(shape_q, dtype),
        ):
            with T.Kernel(rows, heads_kv, batch, threads=combine_threads) as (r, kv_head, bid):
                lse = T.alloc_fragment([num_split], accum_dtype)
                lse_max = T.alloc_fragment([1], accum_dtype)
                lse_logsum = T.alloc_local([1], accum_dtype)
                o_accum = T.alloc_fragment([combine_width], accum_dtype)
                for k in T.Parallel(num_split):
                    lse[k] = glse[bid, kv_head, k, r]
                T.fill(lse_max, -T.infinity(accum_dtype))
                T.reduce_max(lse, lse_max, dim=0, clear=False)
                # Weights relative to the max keep the normalization term from rounding away.
                lse_logsum[0] = 0
                for k in T.serial(num_split):
                    lse_logsum[0] += T.exp2(glse[bid, kv_head, k, r] - lse_max[0])
                lse_logsum[0] = T.log2(lse_logsum[0]) + lse_max[0]
                T.clear(o_accum)
                for k in T.serial(num_split):
                    w = T.exp2(glse[bid, kv_head, k, r] - lse_logsum[0])
                    for d in T.Parallel(combine_width):
                        if d < dim:
                            o_accum[d] += Output_partial[bid, kv_head, k, r, d] * w
                # A row no split saw a key for outputs zeros.
                for d in T.Parallel(combine_width):
                    if d < dim:
                        Output[bid, r // group, kv_head * group + r % group, d] = T.if_then_else(
                            lse_max[0] < T.cast(no_key_lse, accum_dtype), 0, o_accum[d]
                        )

        @T.prim_func
        def gqa_decode_split(
            Q: T.Tensor(shape_q, dtype),
            K: T.Tensor(shape_kv, dtype),
            V: T.Tensor(shape_kv, dtype),
            real_seqlen_kv: T.Tensor([batch], T.int32),
            block_table: T.Tensor([batch, max_pages_per_req], T.int32),
            glse: T.Tensor(shape_lse, accum_dtype),
            Output_partial: T.Tensor(part_shape, dtype),
            Output: T.Tensor(shape_q, dtype),
        ):
            _gqa_decode_split(Q, K, V, real_seqlen_kv, block_table, glse, Output_partial)
            combine(glse, Output_partial, Output)

        return gqa_decode_split

    return _func
