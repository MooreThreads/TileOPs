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
def build(batch, heads, rows, pool, dim, page_size, pages, causal, scale, dtype):
    block_m, block_n, squad = 16, 64, 128
    score_scale = scale * LOG2E
    floor = finite_max_floor(score_scale)
    softmax = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @T.prim_func
    def paged_mha_single(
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
            ks = T.alloc_shared((block_n, dim), dtype)
            vs = T.alloc_shared((block_n, dim), dtype)
            prob = T.alloc_shared((block_m, block_n), dtype)
            scores = T.alloc_fragment((block_m, block_n), "float32")
            accum = T.alloc_fragment((block_m, dim), "float32")
            peak = T.alloc_fragment((block_m,), "float32")
            previous = T.alloc_fragment((block_m,), "float32")
            alpha = T.alloc_fragment((block_m,), "float32")
            panel_mass = T.alloc_fragment((block_m,), "float32")
            mass = T.alloc_fragment((block_m,), "float32")
            k_ready = T.alloc_barrier(1)
            v_ready = T.alloc_barrier(1)
            k_free = T.alloc_barrier(squad)
            v_free = T.alloc_barrier(squad)
            row0 = tile * block_m
            length = lengths[request]
            end = T.max(0, length - rows + T.min(row0 + block_m, rows)) if causal else length
            panels = T.ceildiv(end, block_n)
            lane = T.get_thread_binding()
            with T.ws(1):
                if lane == squad:
                    for panel in T.serial(panels):
                        start = panel * block_n
                        phase = panel % 2
                        physical = (
                            table[request, start // page_size] * page_size + start % page_size
                        )
                        if panel > 0:
                            T.barrier_wait(k_free, phase ^ 1)
                        T.tma_copy(key[physical : physical + block_n, head, :], ks, barrier=k_ready)
                        T.barrier_arrive(k_ready)
                        if panel > 0:
                            T.barrier_wait(v_free, phase ^ 1)
                        T.tma_copy(
                            value[physical : physical + block_n, head, :], vs, barrier=v_ready
                        )
                        T.barrier_arrive(v_ready)
            with T.ws(0):
                for row, channel in T.Parallel(block_m, dim):
                    qs[row, channel] = T.if_then_else(
                        row0 + row < rows,
                        query[request, T.min(row0 + row, rows - 1), head, channel],
                        0,
                    )
                T.clear(accum)
                T.clear(mass)
                T.fill(peak, floor)
                T.sync_threads(8, squad)
                for panel in T.serial(panels):
                    start = panel * block_n
                    T.barrier_wait(k_ready, panel % 2)
                    T.gemm(
                        qs,
                        ks,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.barrier_arrive(k_free)
                    full = start + block_n <= length
                    if causal:
                        full = full & (start + block_n - 1 <= length - rows + row0)
                    if not full:
                        for row, column in T.Parallel(block_m, block_n):
                            visible = start + column < length
                            if causal:
                                visible = visible & (start + column <= length - rows + row0 + row)
                            scores[row, column] = T.if_then_else(
                                visible, scores[row, column], -T.infinity("float32")
                            )
                    softmax(scores, peak, previous, alpha, panel_mass, mass)
                    T.copy(scores, prob)
                    rescale(accum, alpha)
                    T.barrier_wait(v_ready, panel % 2)
                    if start + block_n > length:
                        for row, channel in T.Parallel(block_n, dim):
                            if start + row >= length:
                                vs[row, channel] = 0
                    T.sync_threads(8, squad)
                    T.gemm(prob, vs, accum, policy=T.GemmWarpPolicy.FullRow)
                    T.barrier_arrive(v_free)
                for row, channel in T.Parallel(block_m, dim):
                    if row0 + row < rows:
                        out[request, row0 + row, head, channel] = T.if_then_else(
                            mass[row] > 0, accum[row, channel] / mass[row], 0
                        )

    return paged_mha_single
