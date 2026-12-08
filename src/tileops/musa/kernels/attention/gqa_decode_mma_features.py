import functools

import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
    make_sink_scale,
)
from tileops._kernels.constants import LOG2E
from tileops.musa.kernels.attention.gqa_decode_roles import role_decode

DECODE_BLOCK_M = 16


def decode_mma(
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
    *,
    arch,
):
    def run(q, k, v, sinks):
        compact = k.is_contiguous() and v.is_contiguous()
        panel = 128
        itemsize = k.element_size()
        shared = ((DECODE_BLOCK_M + 4 * panel) * dim + DECODE_BLOCK_M * panel) * itemsize
        role_specialized = (
            arch == 31
            and compact
            and softcap > 0
            and not has_sinks
            and left < 0
            and right < 0
            and group <= DECODE_BLOCK_M
            and dim % 64 == 0
            and k.shape[1] >= 2 * panel
            and shared <= smem_budget
        )
        build = role_decode if role_specialized else _decode_mma
        program = build(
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
            compact,
        )
        return program(q, k, v, sinks)

    return run


@functools.lru_cache(maxsize=32)
def _decode_mma(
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
):
    block_m = DECODE_BLOCK_M
    block_n = 128 if compact_kv else 64
    heads = heads_kv * group
    shared_fixed = block_m * (dim + block_n) * 2 + 256
    stages = min(3, max(1, (smem_budget - shared_fixed) // (4 * block_n * dim)))
    defer_cap = softcap > 0 and not has_sinks
    score_scale = softcap * LOG2E if defer_cap else LOG2E
    online_softmax = make_online_softmax_with_mask_guard(score_scale, "float", block_m, block_n)
    rescale = make_rescale(block_m, dim)
    sink_scale = make_sink_scale(LOG2E, "float32", block_m, head_group=group)

    @tilelang.jit(
        out_idx=[4],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        seqlen = T.dynamic("seqlen")
        qb, qs, qh, qd = T.dynamic("qb, qs, qh, qd")
        kb, ks, kh, kd = T.dynamic("kb, ks, kh, kd")
        vb, vs, vh, vd = T.dynamic("vb, vs, vh, vd")
        kv_shape = (batch, seqlen, heads_kv, dim)
        key_tensor = (
            T.Tensor(kv_shape, dtype)
            if compact_kv
            else T.StridedTensor(kv_shape, (kb, ks, kh, kd), dtype)
        )
        value_tensor = (
            T.Tensor(kv_shape, dtype)
            if compact_kv
            else T.StridedTensor(kv_shape, (vb, vs, vh, vd), dtype)
        )

        @T.prim_func
        def main(
            q: T.StridedTensor((batch, 1, heads, dim), (qb, qs, qh, qd), dtype),
            k: key_tensor,
            v: value_tensor,
            sinks: T.Tensor((heads_kv * group,), "float32"),
            output: T.Tensor((batch, 1, heads, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(group, block_m), heads_kv, batch, threads=128) as (
                tile,
                head,
                request,
            ):
                q_shared = T.alloc_shared((block_m, dim), dtype)
                k_shared = T.alloc_shared((block_n, dim), dtype)
                v_shared = T.alloc_shared((block_n, dim), dtype)
                scores = T.alloc_fragment((block_m, block_n), "float32")
                probabilities = T.alloc_shared((block_m, block_n), dtype)
                accum = T.alloc_fragment((block_m, dim), "float32")
                scores_max = T.alloc_fragment((block_m,), "float32")
                scores_max_prev = T.alloc_fragment((block_m,), "float32")
                scores_scale = T.alloc_fragment((block_m,), "float32")
                scores_sum = T.alloc_fragment((block_m,), "float32")
                logsum = T.alloc_fragment((block_m,), "float32")
                inverse = T.alloc_fragment((block_m,), "float32")
                for row, channel in T.Parallel(block_m, dim):
                    query = tile * block_m + row
                    q_shared[row, channel] = T.if_then_else(
                        query < group,
                        q[request, 0, head * group + query, channel],
                        T.cast(0, dtype),
                    )
                T.clear(accum)
                T.clear(logsum)
                T.fill(scores_max, -T.infinity("float32"))
                for chunk in T.Pipelined(T.ceildiv(seqlen, block_n), num_stages=stages):
                    start = chunk * block_n
                    T.copy(
                        k[request, start : start + block_n, head, :],
                        k_shared,
                        disable_tma=not compact_kv,
                    )
                    T.copy(
                        v[request, start : start + block_n, head, :],
                        v_shared,
                        disable_tma=not compact_kv,
                    )
                    T.clear(scores)
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for row, column in T.Parallel(block_m, block_n):
                        position = chunk * block_n + column
                        valid = (tile * block_m + row < group) & (position < seqlen)
                        if left >= 0:
                            valid = valid & (position >= seqlen - 1 - left)
                        if right >= 0:
                            valid = valid & (position <= seqlen - 1 + right)
                        scaled = scores[row, column] * T.float32(scale)
                        value = scaled
                        if softcap > 0:
                            value = T.tanh(scaled / T.float32(softcap))
                            if not defer_cap:
                                value = value * T.float32(softcap)
                        scores[row, column] = T.if_then_else(valid, value, -T.infinity("float32"))
                    online_softmax(
                        scores, scores_max, scores_max_prev, scores_scale, scores_sum, logsum
                    )
                    T.copy(scores, probabilities)
                    rescale(accum, scores_scale)
                    T.gemm(probabilities, v_shared, accum, policy=T.GemmWarpPolicy.FullRow)
                for row in T.Parallel(block_m):
                    inverse[row] = T.if_then_else(logsum[row] > 0, 1.0 / logsum[row], 0)
                if has_sinks:
                    sink_scale(scores_max, logsum, sinks, head * group, inverse, tile * block_m)
                for row, channel in T.Parallel(block_m, dim):
                    if tile * block_m + row < group:
                        output[request, 0, head * group + tile * block_m + row, channel] = (
                            T.if_then_else(inverse[row] > 0, accum[row, channel] * inverse[row], 0)
                        )

        return main

    return build()
