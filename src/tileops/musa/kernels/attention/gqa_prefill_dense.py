"""Tile-aligned dense causal GQA prefill on MUSA."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E

BLOCK_M, BLOCK_N, STAGES = 32, 64, 2
_PACKED_M, _PACKED_STAGES, _PACKED_THREADS = 256, 3, 512
_SHORT_PACKED_TILES, _SHORT_PACKED_THREADS = (16, 64), 128
_PACKED_SMALL_M = _PACKED_M // 2


def short_packed_dense_prefill(call):
    seq_q, seq_kv, dim = call.max_seqlen_q, call.seqlen_kv, call.dim
    group = call.heads // call.heads_kv
    packed_rows = seq_q * group
    shared_elements = (packed_rows + 4 * BLOCK_N) * dim + packed_rows * BLOCK_N
    return (
        call.arch == 31
        and call.dtype in (torch.float16, torch.bfloat16)
        and call.is_causal
        and not call.has_sinks
        and not call.softcap
        and not call.is_fp8
        and not call.fuse_rope
        and (call.sm_scale is None or call.sm_scale > 0)
        and call.window_size_left < 0
        and call.window_size_right < 0
        and 1 < seq_q < BLOCK_M
        and seq_q <= seq_kv
        and packed_rows in _SHORT_PACKED_TILES
        and seq_kv % BLOCK_N == 0
        and dim % 32 == 0
        and call.batch * call.heads_kv >= call.sm_count
        and shared_elements * call.dtype.itemsize + 256 <= call.smem_budget
    )


def use_dense_prefill(call):
    """Use full tiles and a staged KV scan if one query wave fills the device."""
    seq_q, seq_kv, dim = call.max_seqlen_q, call.seqlen_kv, call.dim
    grid = call.batch * call.heads * (seq_q // BLOCK_M)
    shared_elements = (BLOCK_M + 2 * STAGES * BLOCK_N) * dim + BLOCK_M * BLOCK_N
    return (
        call.is_causal
        and not call.has_sinks
        and not call.softcap
        and call.window_size_left < 0
        and call.window_size_right < 0
        and 0 < seq_q <= seq_kv
        and seq_q % BLOCK_M == 0
        and seq_kv % BLOCK_N == 0
        and dim % 32 == 0
        and grid >= call.sm_count
        and (shared_elements * call.dtype.itemsize + 256) <= call.smem_budget
    )


def packed_dense_prefill_splits(call):
    """Split the packed KV scan only when there are not enough independent output tiles."""
    group = call.heads // call.heads_kv
    if group < 2 or _PACKED_M % group:
        return 0
    seq_q, seq_kv = call.max_seqlen_q, call.seqlen_kv
    rows = _PACKED_M // group
    grid = call.batch * call.heads_kv * (seq_q // rows)
    shared_elements = (_PACKED_M + 2 * _PACKED_STAGES * BLOCK_N) * call.dim + _PACKED_M * BLOCK_N
    if not (
        call.arch == 31
        and call.dtype == torch.bfloat16
        and not call.is_fp8
        and not call.fuse_rope
        and (call.sm_scale is None or call.sm_scale > 0)
        and seq_q % rows == 0
        and seq_kv - seq_q >= 2 * rows
        and shared_elements * call.dtype.itemsize <= call.smem_budget
    ):
        return 0
    if grid >= 2 * call.sm_count:
        return 1
    splits = 4
    if (
        grid < call.sm_count <= splits * grid
        and seq_kv % (splits * BLOCK_N) == 0
        and seq_q <= seq_kv // splits
    ):
        return splits
    return 0


def packed_dense_prefill_block_n(call, splits):
    group = call.heads // call.heads_kv
    block_m = _PACKED_SMALL_M if _PACKED_SMALL_M % group == 0 else _PACKED_M
    wide_n = 2 * BLOCK_N
    shared_elements = (block_m + 4 * wide_n) * call.dim + block_m * wide_n
    if (
        call.seqlen_kv % (splits * wide_n) == 0
        and shared_elements * call.dtype.itemsize <= call.smem_budget
    ):
        return wide_n
    return BLOCK_N


@functools.lru_cache(maxsize=64)
def packed_dense_prefill(
    batch, seq_q, seq_kv, heads, heads_kv, dim, dtype, scale, *, short=False, block_n=BLOCK_N
):
    group = heads // heads_kv
    block_m = _PACKED_SMALL_M if _PACKED_SMALL_M % group == 0 else _PACKED_M
    if short:
        block_m = seq_q * group
    rows = block_m // group
    offset = seq_kv - seq_q
    consumers = _SHORT_PACKED_THREADS if short else _PACKED_THREADS
    squads = tuple(range(consumers // 128))
    online = make_online_softmax_with_mask_guard(scale * LOG2E, "float32", block_m, block_n)
    defer = not short and block_m == 128 and block_n == 128
    mass_layout = T.Fragment(
        (block_m, 8),
        forward_thread_fn=lambda row, lane: row // 32 * 128 + row % 16 * 8 + lane,
        forward_index_fn=lambda row, lane: row % 32 // 16,
    )
    score_scale = scale * LOG2E
    rescale = make_rescale(block_m, dim)

    @tilelang.jit(
        out_idx=[3],
        target="musa",
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
            tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        q_shape = (batch, seq_q, heads, dim)
        kv_shape = (batch, seq_kv, heads_kv, dim)

        @T.prim_func
        def main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            output: T.Tensor(q_shape, dtype),
        ):
            with T.Kernel(seq_q // rows, heads_kv, batch, threads=consumers + 128) as (
                tile,
                head,
                request,
            ):
                q_shared = T.alloc_shared((block_m, dim), dtype)
                k_shared = T.alloc_shared((2, block_n, dim), dtype)
                v_shared = T.alloc_shared((2, block_n, dim), dtype)
                probs = T.alloc_shared((block_m, block_n), dtype)
                scores = T.alloc_fragment((block_m, block_n), "float32")
                acc = T.alloc_fragment((block_m, dim), "float32")
                peak = T.alloc_fragment((block_m,), "float32")
                old_peak = T.alloc_fragment((block_m,), "float32")
                factor = T.alloc_fragment((block_m,), "float32")
                block_sum = T.alloc_fragment((block_m,), "float32")
                total = T.alloc_fragment((block_m,), "float32")
                if defer:
                    lane_total = T.alloc_fragment((block_m, 8), "float32")
                    T.annotate_layout({lane_total: mass_layout})
                key_ready = T.alloc_barrier([1, 1])
                val_ready = T.alloc_barrier([1, 1])
                key_free = T.alloc_barrier([consumers, consumers])
                val_free = T.alloc_barrier([consumers, consumers])

                q_start = tile * rows
                panels = T.ceildiv(offset + q_start + rows, block_n)
                lane = T.get_thread_binding()

                with T.ws(consumers // 128):
                    if lane == consumers:
                        for panel in T.serial(panels):
                            slot = panel % 2
                            if panel >= 2:
                                T.barrier_wait(key_free[slot], panel // 2 % 2 ^ 1)
                            start = panel * block_n
                            T.tma_copy(
                                k[request, start : start + block_n, head, :],
                                k_shared[slot, :, :],
                                barrier=key_ready[slot],
                            )
                            T.barrier_arrive(key_ready[slot])
                    if lane == consumers + 32:
                        for panel in T.serial(panels):
                            slot = panel % 2
                            if panel >= 2:
                                T.barrier_wait(val_free[slot], panel // 2 % 2 ^ 1)
                            start = panel * block_n
                            T.tma_copy(
                                v[request, start : start + block_n, head, :],
                                v_shared[slot, :, :],
                                barrier=val_ready[slot],
                            )
                            T.barrier_arrive(val_ready[slot])

                with T.ws(*squads):
                    for row, channel in T.Parallel(block_m, dim):
                        q_shared[row, channel] = q[
                            request, q_start + row // group, head * group + row % group, channel
                        ]
                    T.clear(acc)
                    if defer:
                        T.clear(lane_total)
                    else:
                        T.clear(total)
                    T.fill(peak, -T.infinity("float32"))
                    T.sync_threads(9, consumers)
                    T.barrier_wait(key_ready[0], 0)
                    T.gemm(
                        q_shared,
                        k_shared[0, :, :],
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                        wg_wait=-1,
                    )
                    T.wait_sqmma()
                    T.barrier_arrive(key_free[0])
                    for panel in T.serial(panels):
                        start = panel * block_n
                        if start + block_n - 1 > offset + q_start:
                            for row, col in T.Parallel(block_m, block_n):
                                scores[row, col] = T.if_then_else(
                                    start + col <= offset + q_start + row // group,
                                    scores[row, col],
                                    -T.infinity("float32"),
                                )
                        if defer:
                            T.copy(peak, old_peak)
                            T.reduce_max(scores, peak, dim=1)
                            for row in T.Parallel(block_m):
                                peak[row] = T.max(T.max(peak[row], old_peak[row]), -1e38)
                                factor[row] = T.exp2((old_peak[row] - peak[row]) * score_scale)
                            for row, col in T.Parallel(block_m, block_n):
                                scores[row, col] = T.exp2(
                                    scores[row, col] * score_scale - peak[row] * score_scale
                                )
                        else:
                            online(scores, peak, old_peak, factor, block_sum, total)
                        T.copy(scores, probs)
                        rescale(acc, factor)
                        T.sync_threads(9, consumers)
                        slot = panel % 2
                        T.barrier_wait(val_ready[slot], panel // 2 % 2)
                        T.gemm(
                            probs,
                            v_shared[slot, :, :],
                            acc,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        if defer:
                            for row, lane_id in T.Parallel(block_m, 8):
                                mass = T.alloc_var("float32", 0)
                                for col in T.unroll(block_n // 8):
                                    mass += scores[row, col * 8 + lane_id]
                                lane_total[row, lane_id] = (
                                    lane_total[row, lane_id] * factor[row] + mass
                                )
                        T.wait_sqmma()
                        T.barrier_arrive(val_free[slot])
                        if panel + 1 < panels:
                            step = panel + 1
                            T.barrier_wait(key_ready[step % 2], step // 2 % 2)
                            T.gemm(
                                q_shared,
                                k_shared[step % 2, :, :],
                                scores,
                                transpose_B=True,
                                clear_accum=True,
                                policy=T.GemmWarpPolicy.FullRow,
                                wg_wait=-1,
                            )
                            T.wait_sqmma()
                            T.barrier_arrive(key_free[step % 2])

                    if defer:
                        T.reduce_sum(lane_total, total, dim=1)
                    for row, channel in T.Parallel(block_m, dim):
                        output[
                            request, q_start + row // group, head * group + row % group, channel
                        ] = T.cast(acc[row, channel] / total[row], dtype)

        return main

    return build()


@functools.lru_cache(maxsize=64)
def dense_prefill(batch, seq_q, seq_kv, heads, heads_kv, dim, dtype, scale):
    group = heads // heads_kv
    offset = seq_kv - seq_q
    online_softmax = make_online_softmax_with_mask_guard(LOG2E, "float32", BLOCK_M, BLOCK_N)
    rescale = make_rescale(BLOCK_M, dim)

    @tilelang.jit(
        out_idx=[3],
        target="musa",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        q_shape = (batch, seq_q, heads, dim)
        kv_shape = (batch, seq_kv, heads_kv, dim)

        @T.prim_func
        def main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            output: T.Tensor(q_shape, dtype),
        ):
            with T.Kernel((seq_q // BLOCK_M) * group, heads_kv, batch, threads=128) as (
                local,
                kv_head,
                request,
            ):
                tile = local // group
                head = kv_head * group + local % group
                q_shared = T.alloc_shared((BLOCK_M, dim), dtype)
                k_shared = T.alloc_shared((BLOCK_N, dim), dtype)
                v_shared = T.alloc_shared((BLOCK_N, dim), dtype)
                scores = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")
                probs = T.alloc_shared((BLOCK_M, BLOCK_N), dtype)
                acc = T.alloc_fragment((BLOCK_M, dim), "float32")
                peak = T.alloc_fragment((BLOCK_M,), "float32")
                old_peak = T.alloc_fragment((BLOCK_M,), "float32")
                factor = T.alloc_fragment((BLOCK_M,), "float32")
                block_sum = T.alloc_fragment((BLOCK_M,), "float32")
                total = T.alloc_fragment((BLOCK_M,), "float32")
                q_row = tile * BLOCK_M
                T.copy(q[request, q_row : q_row + BLOCK_M, head, :], q_shared)
                T.clear(acc)
                T.clear(total)
                T.fill(peak, -T.infinity("float32"))
                for panel in T.Pipelined(
                    T.ceildiv(offset + q_row + BLOCK_M, BLOCK_N), num_stages=STAGES
                ):
                    key = panel * BLOCK_N
                    T.copy(k[request, key : key + BLOCK_N, kv_head, :], k_shared)
                    T.copy(v[request, key : key + BLOCK_N, kv_head, :], v_shared)
                    T.clear(scores)
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for row, col in T.Parallel(BLOCK_M, BLOCK_N):
                        scores[row, col] = T.if_then_else(
                            key + col <= offset + q_row + row,
                            scores[row, col] * T.float32(scale),
                            -T.infinity("float32"),
                        )
                    online_softmax(scores, peak, old_peak, factor, block_sum, total)
                    T.copy(scores, probs)
                    rescale(acc, factor)
                    T.gemm(probs, v_shared, acc, policy=T.GemmWarpPolicy.FullRow)

                for row, col in T.Parallel(BLOCK_M, dim):
                    q_shared[row, col] = T.cast(acc[row, col] / total[row], dtype)
                T.copy(q_shared, output[request, q_row : q_row + BLOCK_M, head, :])

        return main

    return build()
