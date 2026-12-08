"""TME pipeline for aligned grouped NT GEMM with native NK weights."""

import tilelang
import tilelang.language as T
from tilelang.tileop.base import GemmWarpPolicy

from tileops._kernels.grouped_tiling import GroupTiling

_TME_PASSES = {
    tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}


@tilelang.jit(out_idx=[2], target="musa", pass_configs=_TME_PASSES)
def grouped_nt(
    rows, groups, n, k, dtype, block_m, block_n, block_k, stages, threads, weight_cache=None
):
    tiling = GroupTiling(groups, block_m)
    tiles = tiling.tile_upper_bound(rows)

    @T.prim_func
    def main(
        a: T.Tensor((rows, k), dtype),
        b: T.Tensor((groups, n, k), dtype),
        out: T.Tensor((rows, n), dtype),
        sizes: T.Tensor((groups,), "int32"),
        offsets: T.Tensor((groups,), "int32"),
    ):
        with T.Kernel(n // block_n, tiles, threads=threads) as (col_tile, row_tile):
            prefix = T.alloc_shared((groups + 1,), "int32")
            low = T.alloc_local((1,), "int32")
            high = T.alloc_local((1,), "int32")
            index = T.alloc_local((1,), "int32")
            row = T.alloc_local((1,), "int32")
            left = T.alloc_shared((block_m, block_k), dtype)
            right = T.alloc_shared((block_n, block_k), dtype)
            accum = T.alloc_fragment((block_m, block_n), "float32")
            tiling.cumsum(sizes, prefix)
            if row_tile < prefix[groups]:
                tiling.decode(row_tile, prefix, low, high, index, row)
                group = index[0]
                row_base = offsets[group] + row[0]
                col_base = col_tile * block_n
                remaining = sizes[group] - row[0]
                T.clear(accum)
                for step in T.Pipelined(k // block_k, num_stages=stages):
                    T.tma_copy(
                        a[row_base, step * block_k],
                        left,
                        inner_cache_policy="cache_persist",
                        outer_cache_policy="cache_persist",
                    )
                    T.tma_copy(
                        b[group, col_base, step * block_k], right, outer_cache_policy=weight_cache
                    )
                    T.gemm(left, right, accum, transpose_B=True, policy=GemmWarpPolicy.Square)
                for row_idx, col_idx in T.Parallel(block_m, block_n):
                    if row_idx < remaining:
                        out[row_base + row_idx, col_base + col_idx] = accum[row_idx, col_idx]

    return main
