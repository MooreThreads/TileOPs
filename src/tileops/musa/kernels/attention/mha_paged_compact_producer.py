import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    finite_max_floor,
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    compile_flags=["-O3", "-DENABLE_BF16"],
    pass_configs={
        "tl.disable_warp_specialized": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.disable_thread_storage_sync": True,
    },
)
def compact_producer(batch, heads, rows, pool, dim, page_size, pages, causal, scale, dtype):
    block_m, block_n, squad = 16, 64, 128
    score_scale = scale * LOG2E
    floor = finite_max_floor(score_scale)
    softmax = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @T.prim_func
    def paged_mha_producer(
        query: T.Tensor((batch, rows, heads, dim), dtype),
        key: T.Tensor((pool, heads, dim), dtype),
        value: T.Tensor((pool, heads, dim), dtype),
        lengths: T.Tensor((batch,), "int32"),
        table: T.Tensor((batch, pages), "int32"),
        out: T.Tensor((batch, rows, heads, dim), dtype),
    ):
        with T.Kernel(T.ceildiv(rows, block_m), heads, batch, threads=2 * squad) as (
            tile,
            head,
            request,
        ):
            qs = T.alloc_shared((block_m, dim), dtype)
            ks = T.alloc_shared((2, block_n, dim), dtype)
            vs = T.alloc_shared((2, block_n, dim), dtype)
            prob = T.alloc_shared((block_m, block_n), dtype)
            scores = T.alloc_fragment((block_m, block_n), "float32")
            accum = T.alloc_fragment((block_m, dim), "float32")
            peak = T.alloc_fragment((block_m,), "float32")
            previous = T.alloc_fragment((block_m,), "float32")
            alpha = T.alloc_fragment((block_m,), "float32")
            panel_mass = T.alloc_fragment((block_m,), "float32")
            mass = T.alloc_fragment((block_m,), "float32")
            ready = T.alloc_barrier([squad, squad])
            released = T.alloc_barrier([squad, squad])
            row0 = tile * block_m
            length = lengths[request]
            end = T.max(0, length - rows + T.min(row0 + block_m, rows)) if causal else length
            panels = T.ceildiv(end, block_n)
            with T.ws(1):
                for panel in T.serial(panels):
                    start = panel * block_n
                    slot = panel % 2
                    phase = panel // 2 % 2
                    if panel >= 2:
                        T.barrier_wait(released[slot], phase ^ 1)
                    physical = table[request, start // page_size] * page_size + start % page_size
                    if start + block_n <= length:
                        T.tma_copy(
                            key[physical : physical + block_n, head, :],
                            ks[slot, :, :],
                            barrier=ready[slot],
                        )
                        T.tma_copy(
                            value[physical : physical + block_n, head, :],
                            vs[slot, :, :],
                            barrier=ready[slot],
                        )
                    else:
                        for row, channel in T.Parallel(block_n, dim):
                            ks[slot, row, channel] = T.if_then_else(
                                start + row < length, key[physical + row, head, channel], 0
                            )
                            vs[slot, row, channel] = T.if_then_else(
                                start + row < length, value[physical + row, head, channel], 0
                            )
                    T.barrier_arrive(ready[slot])
            with T.ws(0):
                for row, channel in T.Parallel(block_m, dim):
                    qs[row, channel] = T.if_then_else(
                        row0 + row < rows,
                        query[request, T.min(row0 + row, rows - 1), head, channel],
                        0,
                    )
                T.sync_threads(8, squad)
                T.clear(accum)
                T.clear(mass)
                T.fill(peak, floor)
                for panel in T.serial(panels):
                    start = panel * block_n
                    slot = panel % 2
                    T.barrier_wait(ready[slot], panel // 2 % 2)
                    for row, column in T.Parallel(block_m, block_n):
                        visible = (row0 + row < rows) & (start + column < length)
                        if causal:
                            visible = visible & (start + column <= length - rows + row0 + row)
                        scores[row, column] = T.if_then_else(visible, 0, -T.infinity("float32"))
                    T.gemm(
                        qs,
                        ks[slot, :, :],
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    softmax(scores, peak, previous, alpha, panel_mass, mass)
                    T.copy(scores, prob)
                    T.sync_threads(8, squad)
                    rescale(accum, alpha)
                    T.gemm(prob, vs[slot, :, :], accum, policy=T.GemmWarpPolicy.FullRow)
                    T.barrier_arrive(released[slot])
                for row, channel in T.Parallel(block_m, dim):
                    if row0 + row < rows:
                        out[request, row0 + row, head, channel] = T.if_then_else(
                            mass[row] > 0, accum[row, channel] / mass[row], 0
                        )

    return paged_mha_producer
