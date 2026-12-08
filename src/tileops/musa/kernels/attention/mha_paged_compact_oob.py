import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    finite_max_floor,
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E


@tilelang.jit(out_idx=[-1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def compact_channel_oob(batch, heads, rows, pool, dim, page_size, pages, causal, scale, dtype):
    block_m, block_n, threads = 16, 64, 128
    padded = tilelang.next_power_of_2(dim)
    score_scale = scale * LOG2E
    floor = finite_max_floor(score_scale)
    softmax = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    rescale = make_rescale(block_m, padded)

    @T.prim_func
    def paged_mha_oob(
        query: T.Tensor((batch, rows, heads, dim), dtype),
        key: T.Tensor((pool, heads, dim), dtype),
        value: T.Tensor((pool, heads, dim), dtype),
        lengths: T.Tensor((batch,), "int32"),
        table: T.Tensor((batch, pages), "int32"),
        out: T.Tensor((batch, rows, heads, dim), dtype),
    ):
        with T.Kernel(T.ceildiv(rows, block_m), heads, batch, threads=threads) as (
            tile,
            head,
            request,
        ):
            qs = T.alloc_shared((block_m, padded), dtype)
            ks = T.alloc_shared((block_n, padded), dtype)
            vs = T.alloc_shared((block_n, padded), dtype)
            prob = T.alloc_shared((block_m, block_n), dtype)
            scores = T.alloc_fragment((block_m, block_n), "float32")
            accum = T.alloc_fragment((block_m, padded), "float32")
            peak = T.alloc_fragment((block_m,), "float32")
            previous = T.alloc_fragment((block_m,), "float32")
            alpha = T.alloc_fragment((block_m,), "float32")
            panel_mass = T.alloc_fragment((block_m,), "float32")
            mass = T.alloc_fragment((block_m,), "float32")
            ready = T.alloc_barrier(threads)
            row0 = tile * block_m
            length = lengths[request]
            end = T.max(0, length - rows + T.min(row0 + block_m, rows)) if causal else length
            for row, channel in T.Parallel(block_m, padded):
                qs[row, channel] = T.if_then_else(
                    (row0 + row < rows) & (channel < dim),
                    query[request, T.min(row0 + row, rows - 1), head, channel],
                    0,
                )
            T.clear(accum)
            T.clear(mass)
            T.fill(peak, floor)
            for panel in T.serial(T.ceildiv(end, block_n)):
                start = panel * block_n
                physical = table[request, start // page_size] * page_size + start % page_size
                if start + block_n <= length:
                    T.tma_copy(key[physical : physical + block_n, head, :padded], ks, barrier=ready)
                    T.tma_copy(
                        value[physical : physical + block_n, head, :padded], vs, barrier=ready
                    )
                    T.barrier_arrive(ready)
                    T.barrier_wait(ready, panel % 2)
                else:
                    for row, channel in T.Parallel(block_n, padded):
                        live = (start + row < length) & (channel < dim)
                        ks[row, channel] = T.if_then_else(
                            live, key[physical + row, head, channel], 0
                        )
                        vs[row, channel] = T.if_then_else(
                            live, value[physical + row, head, channel], 0
                        )
                for row, column in T.Parallel(block_m, block_n):
                    visible = (row0 + row < rows) & (start + column < length)
                    if causal:
                        visible = visible & (start + column <= length - rows + row0 + row)
                    scores[row, column] = T.if_then_else(visible, 0, -T.infinity("float32"))
                T.gemm(qs, ks, scores, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                softmax(scores, peak, previous, alpha, panel_mass, mass)
                T.copy(scores, prob)
                rescale(accum, alpha)
                T.gemm(prob, vs, accum, policy=T.GemmWarpPolicy.FullRow)
            for row, channel in T.Parallel(block_m, padded):
                if (row0 + row < rows) & (channel < dim):
                    out[request, row0 + row, head, channel] = T.if_then_else(
                        mass[row] > 0, accum[row, channel] / mass[row], 0
                    )

    return paged_mha_oob
