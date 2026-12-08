import tilelang
import tilelang.language as T

ROWS, COLS, PANEL, LANES, STAGES = 16, 64, 128, 128, 3


def dense_grid_splits(m, n, k, sm_count):
    if not 0 < m <= ROWS or n % COLS or k % PANEL:
        return None
    tiles, steps = n // COLS, k // PANEL
    if not 0 < tiles < sm_count // 2:
        return None
    return next(
        (
            splits
            for splits in (2, 4, 8)
            if sm_count <= tiles * splits < 2 * sm_count
            and steps % splits == 0
            and steps // splits >= STAGES
        ),
        None,
    )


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
def dense_grid_split(m, n, k, splits):
    assert 0 < m <= ROWS and n % COLS == k % (PANEL * splits) == 0
    steps = k // (PANEL * splits)
    assert steps >= STAGES

    @T.macro
    def fetch(a, b, left, right, ready, tile, part, step):
        depth = (part * steps + step) * PANEL
        slot = step % STAGES
        T.tma_copy(
            a[:ROWS, depth : depth + PANEL],
            left[slot, :, :],
            barrier=ready[slot],
            leader_scope_threads=LANES,
            inner_cache_policy="cache_persist",
            outer_cache_policy="cache_persist",
        )
        T.tma_copy(
            b[tile * COLS : (tile + 1) * COLS, depth : depth + PANEL],
            right[slot, :, :],
            barrier=ready[slot],
            leader_scope_threads=LANES,
            inner_cache_policy="cache_once",
            outer_cache_policy="cache_none",
        )
        T.barrier_arrive(ready[slot])

    @T.prim_func
    def w4a16_dense_grid_split(
        a: T.Tensor((m, k), "float16"),
        b: T.Tensor((n, k), "float16"),
        partial: T.Tensor((splits, m, n), "float32"),
    ):
        with T.Kernel(n // COLS, splits, threads=LANES) as (tile, part):
            left = T.alloc_shared((STAGES, ROWS, PANEL), "float16")
            right = T.alloc_shared((STAGES, COLS, PANEL), "float16")
            ready = T.alloc_barrier([LANES] * STAGES)
            acc = T.alloc_fragment((ROWS, COLS), "float32")
            T.clear(acc)
            for first in T.unroll(STAGES - 1):
                fetch(a, b, left, right, ready, tile, part, first)
            for step in T.serial(steps):
                if step + STAGES - 1 < steps:
                    fetch(a, b, left, right, ready, tile, part, step + STAGES - 1)
                slot = step % STAGES
                T.barrier_wait(ready[slot], step // STAGES % 2)
                T.gemm(left[slot, :, :], right[slot, :, :], acc, transpose_B=True, wg_wait=-1)
                T.wait_sqmma()
            for row, col in T.Parallel(ROWS, COLS):
                if row < m:
                    partial[part, row, tile * COLS + col] = acc[row, col]

    return w4a16_dense_grid_split
