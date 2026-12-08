import functools

import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=32)
def decode_mma(batch, heads_kv, group, dim, dtype, scale, lengths_dtype):
    block_m = 32
    block_n = 64
    online_softmax = make_online_softmax_with_mask_guard(scale * LOG2E, "float", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @tilelang.jit(
        out_idx=[4],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        seqlen = T.dynamic("seqlen")
        kb, ks, kh, kd = T.dynamic("kb, ks, kh, kd")
        vb, vs, vh, vd = T.dynamic("vb, vs, vh, vd")

        @T.prim_func
        def main(
            q: T.Tensor((batch, group, heads_kv, dim), dtype),
            k: T.StridedTensor((batch, seqlen, heads_kv, dim), (kb, ks, kh, kd), dtype),
            v: T.StridedTensor((batch, seqlen, heads_kv, dim), (vb, vs, vh, vd), dtype),
            lengths: T.Tensor((batch,), lengths_dtype),
            output: T.Tensor((batch, group, heads_kv, dim), dtype),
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
                for row, channel in T.Parallel(block_m, dim):
                    query = tile * block_m + row
                    q_shared[row, channel] = T.if_then_else(
                        query < group, q[request, query, head, channel], T.cast(0, dtype)
                    )
                T.clear(accum)
                T.clear(logsum)
                T.fill(scores_max, -T.infinity("float32"))
                for chunk in T.Pipelined(T.ceildiv(lengths[request], block_n), num_stages=1):
                    for row, channel in T.Parallel(block_n, dim):
                        position = chunk * block_n + row
                        k_shared[row, channel] = T.if_then_else(
                            position < lengths[request],
                            k[request, position, head, channel],
                            T.cast(0, dtype),
                        )
                        v_shared[row, channel] = T.if_then_else(
                            position < lengths[request],
                            v[request, position, head, channel],
                            T.cast(0, dtype),
                        )
                    for row, column in T.Parallel(block_m, block_n):
                        valid = (tile * block_m + row < group) & (
                            chunk * block_n + column < lengths[request]
                        )
                        scores[row, column] = T.if_then_else(valid, 0, -T.infinity("float32"))
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    online_softmax(
                        scores, scores_max, scores_max_prev, scores_scale, scores_sum, logsum
                    )
                    T.copy(scores, probabilities)
                    rescale(accum, scores_scale)
                    T.gemm(probabilities, v_shared, accum, policy=T.GemmWarpPolicy.FullRow)
                for row, channel in T.Parallel(block_m, dim):
                    if tile * block_m + row < group:
                        output[request, tile * block_m + row, head, channel] = T.if_then_else(
                            logsum[row] > 0, accum[row, channel] / logsum[row], 0
                        )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def gather(batch, capacity, page_size, heads_kv, dim, dtype, lengths_dtype, table_dtype):
    pool_size = T.dynamic("pool_size")
    pages = capacity // page_size

    @T.prim_func
    def main(
        k: T.Tensor((pool_size, heads_kv, dim), dtype),
        v: T.Tensor((pool_size, heads_kv, dim), dtype),
        lengths: T.Tensor((batch,), lengths_dtype),
        table: T.Tensor((batch, pages), table_dtype),
        packed_k: T.Tensor((batch, capacity, heads_kv, dim), dtype),
        packed_v: T.Tensor((batch, capacity, heads_kv, dim), dtype),
    ):
        with T.Kernel(batch, T.ceildiv(capacity * heads_kv * dim, 256), threads=128) as (
            request,
            block,
        ):
            for index in T.Parallel(256):
                linear = block * 256 + index
                position = linear // (heads_kv * dim)
                head = linear // dim % heads_kv
                channel = linear % dim
                if (position < capacity) & (position < lengths[request]):
                    page = table[request, position // page_size]
                    offset = page * page_size + position % page_size
                    packed_k[request, position, head, channel] = k[offset, head, channel]
                    packed_v[request, position, head, channel] = v[offset, head, channel]

    return tilelang.compile(main, out_idx=[])
