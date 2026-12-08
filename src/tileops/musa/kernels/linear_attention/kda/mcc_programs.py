"""MUSA JIT entry points for recurrent KDA decode and split chunk preparation.

These schedules mirror the shared KDA programs, whose JIT builders compile
immediately with NVCC flags. The common TileLang macros are reused directly.
"""

import math

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.linear_attention.channel_gate import (
    exact_fma,
    group_sum,
    log_decay,
    scaled_query,
)
from tileops._kernels.linear_attention.chunk_plan import CHUNK_SIZE
from tileops._kernels.linear_attention.chunk_programs import REFERENCE_BLOCK
from tileops._kernels.linear_attention.delta_decode import key_of
from tileops._kernels.linear_attention.prefill_common import L2NORM_EPS
from tileops._kernels.linear_attention.prepare_split import _key_head, _locate_chunk
from tileops._kernels.state_pool import state_row

_MCC_COMPILE_FLAGS = [
    *(
        flag
        for flag in CUDA_COMPILE_FLAGS
        if flag not in ("--expt-relaxed-constexpr", "--expt-extended-lambda")
    ),
    "-DENABLE_BF16",
    "--use_fast_math",
]


@target_cache(maxsize=32)
def decode_program(
    heads: int,
    value_heads: int,
    dim_k: int,
    dim_v: int,
    dtype: str,
    scale: float,
    l2norm: bool,
    num_seqs: int,
    value_tile: int = 32,
    threads: int = 256,
    *,
    gate_in_kernel: bool = False,
    has_dt_bias: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    pooled: bool = False,
):
    """Build the decode program for one static packed shape.
    *value_tile* is the value columns one block owns. *state_v_first* lays the state
    out value-major, ``[N, HV, V, K]``; *pooled* reads sequence ``n``'s state from slot
    ``slots[n]`` of a state pool and writes the advanced state back there, returning
    only the output.
    """
    H, HV, K, V = heads, value_heads, dim_k, dim_v
    BV = min(value_tile, V)
    tiles = V // BV
    group = HV // H
    accum = "float32"
    lane_group = threads // BV
    key_chunk = K // lane_group
    key_run = math.gcd(key_chunk, 4)

    @tilelang.jit(
        out_idx=[-1] if pooled else [-2, -1],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        target="musa",
        compile_flags=_MCC_COMPILE_FLAGS,
    )
    def build():
        def channel_decay(g, a_log, dt_bias, iseq, ihv, j):
            """The decay factor of key channel *j*."""
            if gate_in_kernel:
                return T.exp2(
                    log_decay(
                        g[0, iseq, ihv, j],
                        a_log[ihv],
                        dt_bias[ihv * K + j] if has_dt_bias else T.float32(0.0),
                        lower_bound,
                    )
                    * LOG2E
                )
            return T.exp2(T.cast(g[0, iseq, ihv, j], accum) * LOG2E)

        def coordinates(block):
            """The value tile, sequence, value head and key head of a block launched in the
            state's memory order."""
            iseq = block // (tiles * HV)
            ihv = block // tiles - iseq * HV
            return block % tiles, iseq, ihv, ihv // group

        @T.macro
        def stage_rows(q, k, g, a_log, dt_bias, iseq, ih, ihv, tx, q_s, k_s, d_s):
            """Stage the query, key and decay rows in shared memory."""
            for i in T.serial(T.ceildiv(K, threads)):
                j = tx + i * threads
                if j < K:
                    q_s[j] = T.cast(q[0, iseq, ih, j], accum)
                    k_s[j] = T.cast(k[0, iseq, ih, j], accum)
                    d_s[j] = channel_decay(g, a_log, dt_bias, iseq, ihv, j)
            T.sync_threads()

        @T.macro
        def row_gain(row_s, tx):
            """The inverse norm of a staged row. Every warp folds the whole row, so the norm
            lands in every thread with no second pass over shared memory."""
            square = T.alloc_var(accum, init=0.0)
            lane = tx % WARP_LANES
            for i in T.serial(T.ceildiv(K, WARP_LANES)):
                j = lane + i * WARP_LANES
                if j < K:
                    square += row_s[j] * row_s[j]
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                square += T.shfl_xor(square, 1 << stage, width=WARP_LANES)
            return T.rsqrt(square + L2NORM_EPS)

        @T.macro
        def row_gains(q_s, k_s, tx):
            """The query and key gains: the scale, and under l2norm the inverse row norms."""
            if l2norm:
                return row_gain(q_s, tx) * scale, row_gain(k_s, tx)
            return scale, 1.0

        @T.macro
        def compute_value_major(q, k, v, g, beta, h0, o, ht, a_log, dt_bias, slots):
            with T.Kernel(num_seqs * HV * tiles, threads=threads) as (block,):
                tx = T.get_thread_binding()
                iv, iseq, ihv, ih = coordinates(block)
                row = iv * BV + tx // lane_group
                rank = tx % lane_group
                q_s = T.alloc_shared([K], accum)
                k_s = T.alloc_shared([K], accum)
                d_s = T.alloc_shared([K], accum)
                state = T.alloc_local([key_chunk], accum)
                old = T.alloc_var(accum, init=0.0)
                out = T.alloc_var(accum, init=0.0)
                for run in T.serial(key_chunk // key_run):
                    for e in T.vectorized(key_run):
                        state[run * key_run + e] = h0[
                            state_row(slots, iseq),
                            ihv,
                            row,
                            key_of(rank, run * key_run + e, lane_group, key_run),
                        ]
                stage_rows(q, k, g, a_log, dt_bias, iseq, ih, ihv, tx, q_s, k_s, d_s)
                k_gain = row_gain(k_s, tx) if l2norm else 1.0
                for i in T.serial(key_chunk):
                    state[i] = state[i] * d_s[key_of(rank, i, lane_group, key_run)]
                    old += state[i] * k_s[key_of(rank, i, lane_group, key_run)]
                for stage in T.unroll(lane_group.bit_length() - 1):
                    old += T.shfl_xor(old, 1 << stage, width=lane_group)
                old_gain = T.alloc_var(accum, init=k_gain)
                if l2norm:  # noqa: SIM102
                    if T.all_sync(T.isfinite(old * k_gain)) == 0:
                        old = 0.0
                        for i in T.serial(key_chunk):
                            old += state[i] * (k_s[key_of(rank, i, lane_group, key_run)] * k_gain)
                        for stage in T.unroll(lane_group.bit_length() - 1):
                            old += T.shfl_xor(old, 1 << stage, width=lane_group)
                        old_gain = 1.0
                written = T.cast(beta[0, iseq, ihv], accum) * (
                    T.cast(v[0, iseq, ihv, row], accum) - old * old_gain
                )
                for i in T.serial(key_chunk):
                    state[i] = (
                        state[i] + k_s[key_of(rank, i, lane_group, key_run)] * k_gain * written
                    )
                    out += state[i] * q_s[key_of(rank, i, lane_group, key_run)]
                for run in T.serial(key_chunk // key_run):
                    for e in T.vectorized(key_run):
                        ht[
                            state_row(slots, iseq),
                            ihv,
                            row,
                            key_of(rank, run * key_run + e, lane_group, key_run),
                        ] = state[run * key_run + e]
                for stage in T.unroll(lane_group.bit_length() - 1):
                    out += T.shfl_xor(out, 1 << stage, width=lane_group)
                q_gain = row_gain(q_s, tx) * scale if l2norm else scale
                out *= q_gain
                if T.all_sync(T.isfinite(out)) == 0:
                    out = 0.0
                    for i in T.serial(key_chunk):
                        out += state[i] * (q_s[key_of(rank, i, lane_group, key_run)] * q_gain)
                    for stage in T.unroll(lane_group.bit_length() - 1):
                        out += T.shfl_xor(out, 1 << stage, width=lane_group)
                if rank == 0:
                    o[0, iseq, ihv, row] = T.cast(out, dtype)

        vector = 4
        col_lanes = BV // vector
        row_groups = threads // col_lanes
        assert threads % col_lanes == 0 and K % row_groups == 0, (
            f"{threads} threads over {col_lanes} column runs do not split {K} key rows evenly"
        )
        rows_per = K // row_groups

        @T.macro
        def share_sums(part, part_s, rank, lane):
            """Publish a lane's partial sums of its column run for the other ranks."""
            for e in T.unroll(vector):
                part_s[rank, lane * vector + e] = part[e]
            T.sync_threads()

        @T.macro
        def sum_ranks(part_s, lane, total):
            """Sum the partial sums of the lane's column run over every rank."""
            for e in T.unroll(vector):
                total[e] = 0.0
            for r in T.unroll(row_groups):
                for e in T.unroll(vector):
                    total[e] += part_s[r, lane * vector + e]

        @T.macro
        def compute(q, k, v, g, beta, h0, o, ht, a_log, dt_bias, slots):
            with T.Kernel(num_seqs * HV * tiles, threads=threads) as (block,):
                tx = T.get_thread_binding()
                iv, iseq, ihv, ih = coordinates(block)
                lane = tx % col_lanes
                rank = tx // col_lanes
                v0 = iv * BV + lane * vector
                q_s = T.alloc_shared([K], accum)
                k_s = T.alloc_shared([K], accum)
                d_s = T.alloc_shared([K], accum)
                part_s = T.alloc_shared([row_groups, BV], accum)
                state = T.alloc_local([rows_per * vector], accum)
                part = T.alloc_local([vector], accum)
                written = T.alloc_local([vector], accum)
                for r in T.unroll(rows_per):
                    for e in T.vectorized(vector):
                        state[r * vector + e] = h0[
                            state_row(slots, iseq), ihv, rank + r * row_groups, v0 + e
                        ]
                stage_rows(q, k, g, a_log, dt_bias, iseq, ih, ihv, tx, q_s, k_s, d_s)
                q_gain, k_gain = row_gains(q_s, k_s, tx)
                for e in T.unroll(vector):
                    part[e] = 0.0
                for r in T.unroll(rows_per):
                    for e in T.unroll(vector):
                        state[r * vector + e] = state[r * vector + e] * d_s[rank + r * row_groups]
                        part[e] += state[r * vector + e] * (k_s[rank + r * row_groups] * k_gain)
                share_sums(part, part_s, rank, lane)
                sum_ranks(part_s, lane, written)
                for e in T.unroll(vector):
                    written[e] = T.cast(beta[0, iseq, ihv], accum) * (
                        T.cast(v[0, iseq, ihv, v0 + e], accum) - written[e]
                    )
                    part[e] = 0.0
                for r in T.unroll(rows_per):
                    for e in T.unroll(vector):
                        state[r * vector + e] = (
                            state[r * vector + e] + k_s[rank + r * row_groups] * k_gain * written[e]
                        )
                        part[e] += state[r * vector + e] * (q_s[rank + r * row_groups] * q_gain)
                for r in T.unroll(rows_per):
                    for e in T.vectorized(vector):
                        ht[state_row(slots, iseq), ihv, rank + r * row_groups, v0 + e] = state[
                            r * vector + e
                        ]
                T.sync_threads()
                share_sums(part, part_s, rank, lane)
                if rank == 0:
                    sum_ranks(part_s, lane, written)
                    for e in T.unroll(vector):
                        o[0, iseq, ihv, v0 + e] = T.cast(written[e], dtype)

        body = compute_value_major if state_v_first else compute
        state_shape = [num_seqs, HV, V, K] if state_v_first else [num_seqs, HV, K, V]
        pool_shape = [T.dynamic("pool"), *state_shape[1:]]
        a_log_shape = [HV] if gate_in_kernel else [1]
        dt_bias_shape = [HV * K if has_dt_bias else HV] if gate_in_kernel else [1]
        if pooled:

            @T.prim_func
            def main(
                q: T.Tensor([1, num_seqs, H, K], dtype),
                k: T.Tensor([1, num_seqs, H, K], dtype),
                v: T.Tensor([1, num_seqs, HV, V], dtype),
                g: T.Tensor([1, num_seqs, HV, K], dtype),
                beta: T.Tensor([1, num_seqs, HV], dtype),
                h0: T.Tensor(pool_shape, accum),
                slots: T.Tensor([num_seqs], "int32"),
                a_log: T.Tensor(a_log_shape, "float32"),
                dt_bias: T.Tensor(dt_bias_shape, "float32"),
                o: T.Tensor([1, num_seqs, HV, V], dtype),
            ):
                body(q, k, v, g, beta, h0, o, h0, a_log, dt_bias, slots)
        else:

            @T.prim_func
            def main(
                q: T.Tensor([1, num_seqs, H, K], dtype),
                k: T.Tensor([1, num_seqs, H, K], dtype),
                v: T.Tensor([1, num_seqs, HV, V], dtype),
                g: T.Tensor([1, num_seqs, HV, K], dtype),
                beta: T.Tensor([1, num_seqs, HV], dtype),
                h0: T.Tensor(state_shape, accum),
                a_log: T.Tensor(a_log_shape, "float32"),
                dt_bias: T.Tensor(dt_bias_shape, "float32"),
                o: T.Tensor([1, num_seqs, HV, V], dtype),
                ht: T.Tensor(state_shape, accum),
            ):
                body(q, k, v, g, beta, h0, o, ht, a_log, dt_bias, None)

        return main

    return build()


@target_cache(maxsize=64)
def _norm_program(tokens, H, K, dtype, scale):
    """L2-normalized q (times *scale*) and k of *H* heads.
    One warp reduces each of a CTA's *R* rows.
    """
    R = 8

    @tilelang.jit(
        out_idx=[-2, -1],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        target="musa",
        compile_flags=_MCC_COMPILE_FLAGS,
    )
    def build():
        @T.prim_func
        def main(
            q: T.Tensor([1, tokens, H, K], dtype),
            k: T.Tensor([1, tokens, H, K], dtype),
            qn: T.Tensor([1, tokens, H, K], dtype),
            kn: T.Tensor([1, tokens, H, K], dtype),
        ):
            with T.Kernel(T.ceildiv(tokens * H, R), threads=R * 32) as (block,):
                qf = T.alloc_fragment([R, K], "float32")
                kf = T.alloc_fragment([R, K], "float32")
                qs = T.alloc_fragment([R, K], "float32")
                ks = T.alloc_fragment([R, K], "float32")
                qr = T.alloc_fragment([R], "float32")
                kr = T.alloc_fragment([R], "float32")
                T.annotate_layout(
                    {
                        qf: T.Fragment(
                            [R, K],
                            forward_thread_fn=lambda r, c: r * 32 + c % 32,
                            forward_index_fn=lambda r, c: c // 32,
                        )
                    }
                )
                for r, c in T.Parallel(R, K):
                    row = block * R + r
                    qf[r, c] = T.if_then_else(
                        row < tokens * H,
                        T.cast(q[0, row // H, row % H, c], "float32"),
                        0.0,
                    )
                    kf[r, c] = T.if_then_else(
                        row < tokens * H,
                        T.cast(k[0, row // H, row % H, c], "float32"),
                        0.0,
                    )
                    qs[r, c] = qf[r, c] * qf[r, c]
                    ks[r, c] = kf[r, c] * kf[r, c]
                T.reduce_sum(qs, qr, dim=1)
                T.reduce_sum(ks, kr, dim=1)
                for r, c in T.Parallel(R, K):
                    row = block * R + r
                    if row < tokens * H:
                        qn[0, row // H, row % H, c] = T.cast(
                            qf[r, c] * T.rsqrt(qr[r] + L2NORM_EPS) * scale, dtype
                        )
                        kn[0, row // H, row % H, c] = T.cast(
                            kf[r, c] * T.rsqrt(kr[r] + L2NORM_EPS), dtype
                        )

        return main

    return build()


@target_cache(maxsize=64)
def _staged_norm_program(rows, K, dtype, scale, rows_per_cta):
    """``_norm_program`` over the flattened ``[rows, K]`` rows, a multiple of R of them.
    Each CTA moves its rows through shared memory with vector copies, then reduces them
    in the same thread layout as ``_norm_program``, so the outputs are the same.
    """
    R = rows_per_cta

    @tilelang.jit(
        out_idx=[-2, -1],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        target="musa",
        compile_flags=_MCC_COMPILE_FLAGS,
    )
    def build():
        @T.prim_func
        def main(
            q: T.Tensor([rows, K], dtype),
            k: T.Tensor([rows, K], dtype),
            qn: T.Tensor([rows, K], dtype),
            kn: T.Tensor([rows, K], dtype),
        ):
            with T.Kernel(rows // R, threads=R * 32) as (block,):
                q_s = T.alloc_shared([R, K], dtype)
                k_s = T.alloc_shared([R, K], dtype)
                qf = T.alloc_fragment([R, K], "float32")
                kf = T.alloc_fragment([R, K], "float32")
                qs = T.alloc_fragment([R, K], "float32")
                ks = T.alloc_fragment([R, K], "float32")
                qr = T.alloc_fragment([R], "float32")
                kr = T.alloc_fragment([R], "float32")
                T.annotate_layout(
                    {
                        qf: T.Fragment(
                            [R, K],
                            forward_thread_fn=lambda r, c: r * 32 + c % 32,
                            forward_index_fn=lambda r, c: c // 32,
                        )
                    }
                )
                T.copy(q[block * R, 0], q_s)
                T.copy(k[block * R, 0], k_s)
                for r, c in T.Parallel(R, K):
                    qf[r, c] = T.cast(q_s[r, c], "float32")
                    kf[r, c] = T.cast(k_s[r, c], "float32")
                    qs[r, c] = qf[r, c] * qf[r, c]
                    ks[r, c] = kf[r, c] * kf[r, c]
                T.reduce_sum(qs, qr, dim=1)
                T.reduce_sum(ks, kr, dim=1)
                for r, c in T.Parallel(R, K):
                    q_s[r, c] = T.cast(qf[r, c] * T.rsqrt(qr[r] + L2NORM_EPS) * scale, dtype)
                    k_s[r, c] = T.cast(kf[r, c] * T.rsqrt(kr[r] + L2NORM_EPS), dtype)
                T.copy(q_s, qn[block * R, 0])
                T.copy(k_s, kn[block * R, 0])

        return main

    return build()


@target_cache(maxsize=64)
def _offdiagonal_program(
    total_tokens, num_seqs, heads, dim_k, dtype, grid_chunks=None, qscale=None, key_heads=None
):
    """Six off-diagonal 16x16 tiles of both Gram matrices as FP32 dot products.
    Each row block keeps its first row as the reference: the left factor
    x_r * exp2(g_r - g_ref) and the right factor k_s * exp2(g_ref - g_s) are formed in
    FP32. A raw gate's log decays share one sign, so its prefix is monotone and neither
    factor exceeds the decay of the pair it belongs to; with a nonincreasing prefix
    neither exceeds its input. Every entry is then an exactly rounded FP32 fused
    multiply-add chain over a lane's K / 8 channels and an eight-lane butterfly, without
    flushing subnormal values. These keep
    the lower-order cross terms that tensor-core products of BF16 splits of the factors
    drop.
    """
    BT, BC, K, HV = CHUNK_SIZE, REFERENCE_BLOCK, dim_k, heads
    G = HV // (key_heads or HV)
    GROUP = 8
    VEC = 4
    SEGS = K // (GROUP * VEC)
    CH = SEGS * VEC
    PAIR = 2
    COLS = 4
    assert GROUP == 8 and 2 * PAIR * COLS == 16, "the widths group_sum reduces"
    accum = "float32"
    tiling = GroupTiling(num_seqs, BT)
    chunks = grid_chunks or tiling.tile_upper_bound(total_tokens)
    grid = chunks * HV
    mode = "split" if grid < 256 else ("concurrent" if grid < 2048 else "walk")
    threads = 64 if mode == "walk" else (256 if grid <= 96 else 128)
    splits = threads // 64

    @tilelang.jit(
        out_idx=[],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        target="musa",
        compile_flags=_MCC_COMPILE_FLAGS,
    )
    def build():
        @T.macro
        def right_factors(k, gc, rs, bos, ih, rb, roff):
            for s, c in T.Parallel(rb, K):
                rs[roff + s, c] = T.cast(k[0, bos + s, _key_head(ih, G), c], accum) * T.exp2(
                    gc[0, bos + rb, ih, c] - gc[0, bos + s, ih, c]
                )

        @T.macro
        def left_factors(q, k, gc, bufs, bos, rows, ih, tx, rb):
            tq, tk, tg, tr, lq, lk, rv, acc = bufs
            lane = tx % 32
            warp = tx // 32
            part = lane % GROUP
            slot = lane // GROUP
            row0 = rb + (warp % 2) * (BC // 2) + slot * PAIR
            for p in T.unroll(PAIR):
                token = T.min(bos + row0 + p, total_tokens - 1)
                for m in T.unroll(SEGS):
                    c0 = m * GROUP * VEC + part * VEC
                    for v in T.vectorized(VEC):
                        tq[v] = q[0, token, _key_head(ih, G), c0 + v]
                    for v in T.vectorized(VEC):
                        tk[v] = k[0, token, _key_head(ih, G), c0 + v]
                    for v in T.vectorized(VEC):
                        tg[v] = gc[0, token, ih, c0 + v]
                    for v in T.vectorized(VEC):
                        tr[v] = gc[0, bos + rb, ih, c0 + v]
                    for v in T.unroll(VEC):
                        lq[p * CH + m * VEC + v] = T.if_then_else(
                            row0 + p < rows,
                            scaled_query(T.cast(tq[v], accum), qscale) * T.exp2(tg[v] - tr[v]),
                            0.0,
                        )
                        lk[p * CH + m * VEC + v] = T.if_then_else(
                            row0 + p < rows, T.cast(tk[v], accum) * T.exp2(tg[v] - tr[v]), 0.0
                        )

        @T.macro
        def columns(kk, qk, rs, bufs, bos, rows, ih, tx, rb, roff, col0, batches):
            tq, tk, tg, tr, lq, lk, rv, acc = bufs
            lane = tx % 32
            warp = tx // 32
            part = lane % GROUP
            slot = lane // GROUP
            row0 = rb + (warp % 2) * (BC // 2) + slot * PAIR
            for cg in T.serial(batches):
                for e in T.unroll(2 * PAIR * COLS):
                    acc[e] = 0.0
                for m in T.unroll(SEGS):
                    for j in T.unroll(COLS):
                        for v in T.vectorized(VEC):
                            rv[j * VEC + v] = rs[
                                roff + col0 + cg * COLS + j, m * GROUP * VEC + part * VEC + v
                            ]
                    for v in T.unroll(VEC):
                        for j in T.unroll(COLS):
                            for p in T.unroll(PAIR):
                                acc[p * 2 * COLS + j * 2] = exact_fma(
                                    lk[p * CH + m * VEC + v],
                                    rv[j * VEC + v],
                                    acc[p * 2 * COLS + j * 2],
                                )
                                acc[p * 2 * COLS + j * 2 + 1] = exact_fma(
                                    lq[p * CH + m * VEC + v],
                                    rv[j * VEC + v],
                                    acc[p * 2 * COLS + j * 2 + 1],
                                )
                group_sum(acc, part, 16)
                if row0 + part // COLS < rows:
                    kk[0, bos + row0 + part // COLS, ih, col0 + cg * COLS + part % COLS] = acc[0]
                    qk[0, bos + row0 + part // COLS, ih, col0 + cg * COLS + part % COLS] = acc[1]

        @T.macro
        def row_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, rb):
            right_factors(k, gc, rs, bos, ih, rb, 0)
            left_factors(q, k, gc, bufs, bos, rows, ih, tx, rb)
            T.sync_threads()
            col0 = (tx // 64) * (rb // splits)
            columns(kk, qk, rs, bufs, bos, rows, ih, tx, rb, 0, col0, rb // splits // COLS)
            T.sync_threads()

        @T.macro
        def pair_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, rb, roff):
            left_factors(q, k, gc, bufs, bos, rows, ih, tx, rb)
            columns(kk, qk, rs, bufs, bos, rows, ih, tx, rb, roff, 0, rb // COLS)

        @T.prim_func
        def main(
            q: T.Tensor([1, total_tokens, HV // G, K], dtype),
            k: T.Tensor([1, total_tokens, HV // G, K], dtype),
            gc: T.Tensor([1, total_tokens, HV, K], accum),
            cu: T.Tensor([num_seqs + 1], "int64"),
            kk: T.Tensor([1, total_tokens, HV, BT], accum),
            qk: T.Tensor([1, total_tokens, HV, BT], accum),
        ):
            with T.Kernel(3 if mode == "split" else 1, chunks, HV, threads=threads) as (ib, ic, ih):
                tx = T.get_thread_binding()
                cum = T.alloc_shared([num_seqs + 1], "int32")
                rs = T.alloc_shared([BT + 2 * BC if mode == "concurrent" else BT - BC, K], accum)
                tq = T.alloc_local([VEC], dtype)
                tk = T.alloc_local([VEC], dtype)
                tg = T.alloc_local([VEC], accum)
                tr = T.alloc_local([VEC], accum)
                lq = T.alloc_local([PAIR * CH], accum)
                lk = T.alloc_local([PAIR * CH], accum)
                rv = T.alloc_local([COLS * VEC], accum)
                acc = T.alloc_local([2 * PAIR * COLS], accum)
                bufs = (tq, tk, tg, tr, lq, lk, rv, acc)
                tiling.cumsum_offsets(cu, cum)
                bos, rows = _locate_chunk(tiling, BT, ic, cu, cum, num_seqs)
                if mode == "concurrent":
                    if rows > BC:
                        right_factors(k, gc, rs, bos, ih, BC, 0)
                    if rows > 2 * BC:
                        right_factors(k, gc, rs, bos, ih, 2 * BC, BC)
                    if rows > 3 * BC:
                        right_factors(k, gc, rs, bos, ih, 3 * BC, 3 * BC)
                    T.sync_threads()
                    if tx < 64:
                        if rows > 3 * BC:
                            pair_block(
                                q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, 3 * BC, 3 * BC
                            )
                    else:
                        if rows > 2 * BC:
                            pair_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, 2 * BC, BC)
                        if rows > BC:
                            pair_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, BC, 0)
                elif mode == "split":
                    if ib == 0:
                        if rows > 3 * BC:
                            row_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, 3 * BC)
                    elif ib == 1:
                        if rows > 2 * BC:
                            row_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, 2 * BC)
                    elif rows > BC:
                        row_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, BC)
                else:
                    if rows > BC:
                        row_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, BC)
                    if rows > 2 * BC:
                        row_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, 2 * BC)
                    if rows > 3 * BC:
                        row_block(q, k, gc, kk, qk, rs, bufs, bos, rows, ih, tx, 3 * BC)

        return main

    return build()
