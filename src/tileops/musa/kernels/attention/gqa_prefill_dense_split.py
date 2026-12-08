"""Packed causal GQA prefill with parallel KV scans and FP32 softmax merge."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E
from tileops.musa.kernels.attention.gqa_prefill_dense import (
    _PACKED_M,
    _PACKED_SMALL_M,
    _PACKED_STAGES,
    _PACKED_THREADS,
    BLOCK_N,
)


@functools.lru_cache(maxsize=64)
def packed_dense_prefill_split(
    batch, seq_q, seq_kv, heads, heads_kv, dim, dtype, scale, splits, *, block_n=BLOCK_N
):
    group = heads // heads_kv
    block_m = _PACKED_SMALL_M if _PACKED_SMALL_M % group == 0 else _PACKED_M
    stages = _PACKED_STAGES if block_n == BLOCK_N else 2
    rows = block_m // group
    span = seq_kv // splits
    offset = seq_kv - seq_q
    settings = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    partial_settings = {
        **settings,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
    }
    flags = ["-O3", "-DENABLE_BF16"]
    score_scale = scale * LOG2E
    defer_mass = block_m == 128 and block_n == 128
    mass_layout = (
        T.Fragment(
            (block_m, 8),
            forward_thread_fn=lambda row, lane: row // 32 * 128 + row % 16 * 8 + lane,
            forward_index_fn=lambda row, lane: row % 32 // 16,
        )
        if defer_mass
        else None
    )
    online = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @tilelang.jit(
        out_idx=[3, 4, 5], target="musa", pass_configs=partial_settings, compile_flags=flags
    )
    def build_partial():
        q_shape = (batch, seq_q, heads, dim)
        kv_shape = (batch, seq_kv, heads_kv, dim)
        acc_shape = (splits, batch, seq_q, heads, dim)
        stat_shape = (splits, batch, seq_q, heads)

        @T.prim_func
        def partial(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            out_acc: T.Tensor(acc_shape, "float32"),
            out_peak: T.Tensor(stat_shape, "float32"),
            out_sum: T.Tensor(stat_shape, "float32"),
        ):
            with T.Kernel(seq_q // rows, heads_kv, batch * splits, threads=_PACKED_THREADS) as (
                tile,
                head,
                task,
            ):
                request = task % batch
                split = task // batch
                q_shared = T.alloc_shared((block_m, dim), dtype)
                k_shared = T.alloc_shared((block_n, dim), dtype)
                v_shared = T.alloc_shared((block_n, dim), dtype)
                probs = T.alloc_shared((block_m, block_n), dtype)
                scores = T.alloc_fragment((block_m, block_n), "float32")
                acc = T.alloc_fragment((block_m, dim), "float32")
                peak = T.alloc_fragment((block_m,), "float32")
                old_peak = T.alloc_fragment((block_m,), "float32")
                factor = T.alloc_fragment((block_m,), "float32")
                block_sum = T.alloc_fragment((block_m,), "float32")
                total = T.alloc_fragment((block_m,), "float32")
                if defer_mass:
                    lane_total = T.alloc_fragment((block_m, 8), "float32")
                    T.annotate_layout({lane_total: mass_layout})
                q_start = tile * rows
                kv_start = split * span

                lane = T.get_thread_binding()
                if lane < _PACKED_THREADS:
                    for wave in T.unroll(block_m * dim // (8 * _PACKED_THREADS)):
                        packet = wave * _PACKED_THREADS + lane
                        row, channel = packet // (dim // 8), (packet % (dim // 8)) * 8
                        T.thread_async_copy(
                            q[request, q_start + row // group, head * group + row % group, channel],
                            q_shared[row, channel],
                            bytes=16,
                        )
                    T.ptx_commit_group()
                    T.ptx_wait_group(0)
                T.sync_threads()
                T.clear(acc)
                if defer_mass:
                    T.clear(lane_total)
                else:
                    T.clear(total)
                T.fill(peak, -T.infinity("float32"))
                for panel in T.Pipelined(
                    T.ceildiv(T.min(kv_start + span, offset + q_start + rows) - kv_start, block_n),
                    num_stages=stages,
                ):
                    key = kv_start + panel * block_n
                    T.copy(k[request, key : key + block_n, head, :], k_shared)
                    T.copy(v[request, key : key + block_n, head, :], v_shared)
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    if key + block_n - 1 > offset + q_start:
                        for row, col in T.Parallel(block_m, block_n):
                            scores[row, col] = T.if_then_else(
                                key + col <= offset + q_start + row // group,
                                scores[row, col],
                                -T.infinity("float32"),
                            )
                    if defer_mass:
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
                    T.gemm(probs, v_shared, acc, policy=T.GemmWarpPolicy.FullRow)
                    if defer_mass:
                        for row, lane_id in T.Parallel(block_m, 8):
                            mass = T.alloc_var("float32", 0)
                            for col in T.unroll(block_n // 8):
                                mass += scores[row, col * 8 + lane_id]
                            lane_total[row, lane_id] = lane_total[row, lane_id] * factor[row] + mass

                if defer_mass:
                    T.reduce_sum(lane_total, total, dim=1)
                for row, channel in T.Parallel(block_m, dim):
                    out_acc[
                        split, request, q_start + row // group, head * group + row % group, channel
                    ] = acc[row, channel]
                for row in T.Parallel(block_m):
                    token, q_head = q_start + row // group, head * group + row % group
                    out_peak[split, request, token, q_head] = peak[row] * score_scale
                    out_sum[split, request, token, q_head] = total[row]

        return partial

    @tilelang.jit(out_idx=[3], target="musa", pass_configs=settings, compile_flags=flags)
    def build_merge():
        rows_cta = 8
        total_rows = batch * seq_q * heads
        q_shape = (batch, seq_q, heads, dim)
        acc_shape = (splits, batch, seq_q, heads, dim)
        stat_shape = (splits, batch, seq_q, heads)

        @T.prim_func
        def merge(
            acc: T.Tensor(acc_shape, "float32"),
            peak: T.Tensor(stat_shape, "float32"),
            total: T.Tensor(stat_shape, "float32"),
            out: T.Tensor(q_shape, dtype),
        ):
            with T.Kernel(total_rows // rows_cta, threads=256) as tile:
                weights = T.alloc_shared((splits, rows_cta), "float32")
                denom = T.alloc_shared((rows_cta,), "float32")
                for local in T.Parallel(rows_cta):
                    row = tile * rows_cta + local
                    request, token, head = row // (seq_q * heads), row // heads % seq_q, row % heads
                    maximum = T.alloc_var("float32", -T.infinity("float32"))
                    normalizer = T.alloc_var("float32", 0.0)
                    for split in T.unroll(splits):
                        maximum = T.max(maximum, peak[split, request, token, head])
                    for split in T.unroll(splits):
                        weight = T.exp2(peak[split, request, token, head] - maximum)
                        weights[split, local] = weight
                        normalizer += weight * total[split, request, token, head]
                    denom[local] = normalizer
                for local, channel in T.Parallel(rows_cta, dim):
                    row = tile * rows_cta + local
                    request, token, head = row // (seq_q * heads), row // heads % seq_q, row % heads
                    acc_out = T.alloc_var("float32", 0.0)
                    for split in T.unroll(splits):
                        acc_out += weights[split, local] * acc[split, request, token, head, channel]
                    out[request, token, head, channel] = T.cast(acc_out / denom[local], dtype)

        return merge

    partial, merge = build_partial(), build_merge()

    def run(q, k, v):
        return merge(*partial(q, k, v))

    return run
