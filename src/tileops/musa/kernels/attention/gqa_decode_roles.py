import functools

import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    make_rescale,
    make_sink_scale,
)
from tileops._kernels.constants import LOG2E

ROLE_PANEL = 64


@functools.lru_cache(maxsize=32)
def role_decode(
    batch,
    heads_kv,
    group,
    dim,
    dtype,
    scale,
    softcap,
    left,
    right,
    has_sinks,
    smem_budget,
    compact_kv,
    *,
    stages=2,
    burst=False,
):
    rows, panel, consumers = 16, ROLE_PANEL, 128
    heads = heads_kv * group
    defer_cap = softcap > 0 and not has_sinks
    score_scale = softcap * LOG2E if defer_cap else LOG2E
    mass_layout = T.Fragment((rows, 8), forward_thread_fn=lambda row, lane: row * 8 + lane)
    rescale = make_rescale(rows, dim)
    sink_scale = make_sink_scale(LOG2E, "float32", rows, head_group=group)

    @tilelang.jit(
        out_idx=[4],
        target="musa",
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": True,
            "tl.disable_thread_storage_sync": True,
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": burst,
            "tl.enable_reduce_burst": burst,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        seqlen = T.dynamic("seqlen")
        qb, qs, qh, qd = T.dynamic("qb, qs, qh, qd")
        kv_shape = (batch, seqlen, heads_kv, dim)

        @T.macro
        def issue(src, dst, ready, released, head, batch_id):
            for index in T.serial(T.ceildiv(seqlen, panel)):
                slot = index % stages
                epoch = index // stages
                if epoch > 0:
                    T.barrier_wait(released[slot], (epoch - 1) % 2)
                start = index * panel
                T.tma_copy(
                    src[batch_id, start : start + panel, head, :],
                    dst[slot, :, :],
                    barrier=ready[slot],
                )
                T.barrier_arrive(ready[slot])

        @T.prim_func
        def main(
            query: T.StridedTensor((batch, 1, heads, dim), (qb, qs, qh, qd), dtype),
            key: T.Tensor(kv_shape, dtype),
            value: T.Tensor(kv_shape, dtype),
            sinks: T.Tensor((heads,), "float32"),
            output: T.Tensor((batch, 1, heads, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(group, rows), heads_kv, batch, threads=2 * consumers) as (
                tile,
                head,
                batch_id,
            ):
                query_shared = T.alloc_shared((rows, dim), dtype)
                key_ring = T.alloc_shared((stages, panel, dim), dtype)
                value_ring = T.alloc_shared((stages, panel, dim), dtype)
                probabilities = T.alloc_shared((rows, panel), dtype)
                key_ready = T.alloc_barrier([1] * stages)
                value_ready = T.alloc_barrier([1] * stages)
                key_done = T.alloc_barrier([consumers] * stages)
                value_done = T.alloc_barrier([consumers] * stages)
                scores = T.alloc_fragment((rows, panel), "float32")
                acc = T.alloc_fragment((rows, dim), "float32")
                peak = T.alloc_fragment((rows,), "float32")
                prev_peak = T.alloc_fragment((rows,), "float32")
                factor = T.alloc_fragment((rows,), "float32")
                lane_total = T.alloc_fragment((rows, 8), "float32")
                total = T.alloc_fragment((rows,), "float32")
                inverse = T.alloc_fragment((rows,), "float32")
                T.annotate_layout({lane_total: mass_layout})
                lane = T.get_thread_binding()
                query_start = tile * rows

                with T.ws(1):
                    if lane == consumers:
                        issue(key, key_ring, key_ready, key_done, head, batch_id)
                    if lane == consumers + 32:
                        issue(value, value_ring, value_ready, value_done, head, batch_id)

                with T.ws(0):
                    for row, chan in T.Parallel(rows, dim):
                        query_shared[row, chan] = T.if_then_else(
                            query_start + row < group,
                            query[batch_id, 0, head * group + query_start + row, chan],
                            0,
                        )
                    T.clear(acc)
                    T.clear(lane_total)
                    T.fill(peak, -T.infinity("float32"))
                    T.sync_threads(13, consumers)
                    for index in T.serial(T.ceildiv(seqlen, panel)):
                        slot = index % stages
                        epoch = index // stages % 2
                        T.barrier_wait(key_ready[slot], epoch)
                        T.gemm(
                            query_shared,
                            key_ring[slot, :, :],
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        T.wait_sqmma()
                        T.barrier_arrive(key_done[slot])
                        for row, col in T.Parallel(rows, panel):
                            position = index * panel + col
                            valid = (query_start + row < group) & (position < seqlen)
                            if left >= 0:
                                valid = valid & (position >= seqlen - 1 - left)
                            if right >= 0:
                                valid = valid & (position <= seqlen - 1 + right)
                            logit = scores[row, col] * T.float32(scale)
                            if softcap > 0:
                                logit = T.tanh(logit / T.float32(softcap))
                                if not defer_cap:
                                    logit *= T.float32(softcap)
                            scores[row, col] = T.if_then_else(valid, logit, -T.infinity("float32"))
                        T.copy(peak, prev_peak)
                        T.reduce_max(scores, peak, dim=1)
                        for row in T.Parallel(rows):
                            peak[row] = T.max(T.max(peak[row], prev_peak[row]), -1e38)
                            factor[row] = T.exp2((prev_peak[row] - peak[row]) * score_scale)
                        for row, col in T.Parallel(rows, panel):
                            scores[row, col] = T.exp2(
                                scores[row, col] * score_scale - peak[row] * score_scale
                            )
                        T.copy(scores, probabilities)
                        rescale(acc, factor)
                        T.sync_threads(13, consumers)
                        T.barrier_wait(value_ready[slot], epoch)
                        T.gemm(
                            probabilities,
                            value_ring[slot, :, :],
                            acc,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        for row, lane_id in T.Parallel(rows, 8):
                            mass = T.alloc_var("float32", 0)
                            for col in T.unroll(panel // 8):
                                mass += scores[row, col * 8 + lane_id]
                            lane_total[row, lane_id] = lane_total[row, lane_id] * factor[row] + mass
                        T.wait_sqmma()
                        T.barrier_arrive(value_done[slot])

                    T.reduce_sum(lane_total, total, dim=1)
                    for row in T.Parallel(rows):
                        inverse[row] = T.if_then_else(total[row] > 0, 1.0 / total[row], 0)
                    if has_sinks:
                        sink_scale(peak, total, sinks, head * group, inverse, query_start)
                    for row, chan in T.Parallel(rows, dim):
                        if query_start + row < group:
                            output[batch_id, 0, head * group + query_start + row, chan] = (
                                T.if_then_else(inverse[row] > 0, acc[row, chan] * inverse[row], 0)
                            )

        return main

    return build()
