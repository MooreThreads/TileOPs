import tilelang
import tilelang.language as T
from tilelang.tileop.base import GemmWarpPolicy


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: False,
    },
)
def dense_slice(m, n, k):
    rows, columns, inner, lanes, stages = 64, 32, 64, 128, 5
    assert 0 < m <= rows and n % columns == 0 and k % (2 * inner) == 0
    steps = k // (2 * inner)
    assert steps >= stages

    @T.macro
    def fetch(activation, weight, lhs, rhs, ready, tile, start, step):
        depth = (start + step) * inner
        slot = step % stages
        T.tma_copy(
            activation[0:rows, depth : depth + inner],
            lhs[slot, :, :],
            barrier=ready[slot],
            leader_scope_threads=lanes,
            inner_cache_policy="cache_persist",
            outer_cache_policy="cache_persist",
        )
        T.tma_copy(
            weight[tile * columns : (tile + 1) * columns, depth : depth + inner],
            rhs[slot, :, :],
            barrier=ready[slot],
            leader_scope_threads=lanes,
            inner_cache_policy="cache_once",
            outer_cache_policy="cache_none",
        )
        T.mbarrier_arrive(ready[slot])

    @T.macro
    def consume(activation, weight, lhs, rhs, ready, acc, tile, start):
        T.clear(acc)
        for initial in T.unroll(stages - 1):
            fetch(activation, weight, lhs, rhs, ready, tile, start, initial)
        for step in T.serial(steps):
            if step + stages - 1 < steps:
                fetch(activation, weight, lhs, rhs, ready, tile, start, step + stages - 1)
            slot = step % stages
            T.mbarrier_wait_parity(ready[slot], step // stages % 2)
            T.gemm(
                lhs[slot, :, :],
                rhs[slot, :, :],
                acc,
                transpose_B=True,
                policy=GemmWarpPolicy.FullCol,
                wg_wait=-1,
            )
            T.wait_sqmma()

    @T.prim_func
    def main(
        activation: T.Tensor((m, k), "float16"),
        weight: T.Tensor((n, k), "float16"),
        output: T.Tensor((m, n), "float16"),
    ):
        with T.Kernel(n // columns, threads=2 * lanes) as tile:
            left_a = T.alloc_shared((stages, rows, inner), "float16")
            right_a = T.alloc_shared((stages, rows, inner), "float16")
            left_b = T.alloc_shared((stages, columns, inner), "float16")
            right_b = T.alloc_shared((stages, columns, inner), "float16")
            left_ready = T.alloc_barrier([lanes] * stages)
            right_ready = T.alloc_barrier([lanes] * stages)
            left_sum = T.alloc_fragment((rows, columns), "float32")
            right_sum = T.alloc_fragment((rows, columns), "float32")
            peer = T.alloc_shared((rows, columns), "float32")
            with T.ws(0):
                consume(activation, weight, left_a, left_b, left_ready, left_sum, tile, 0)
            with T.ws(1):
                consume(activation, weight, right_a, right_b, right_ready, right_sum, tile, steps)
                T.copy(right_sum, peer)
            T.sync_threads()
            with T.ws(0):
                for row, col in T.Parallel(rows, columns):
                    if row < m:
                        output[row, tile * columns + col] = left_sum[row, col] + peer[row, col]

    return main
