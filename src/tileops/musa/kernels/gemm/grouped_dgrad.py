"""TME pipeline for the large grouped NN FP16 GEMM."""

import tilelang
import tilelang.language as T
from tilelang.tileop.base import GemmWarpPolicy

from tileops._kernels.grouped_tiling import GroupTiling


@tilelang.jit(
    out_idx=[2],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def grouped_dgrad(groups: int, rows: int, n: int, k: int):
    block_m, block_n, block_k, stages, threads = 256, 256, 64, 2, 512
    tiling = GroupTiling(groups, block_m)
    tiles = tiling.tile_upper_bound(rows)

    @T.prim_func
    def main(
        a: T.Tensor((rows, k), "float16"),
        b: T.Tensor((groups, k, n), "float16"),
        out: T.Tensor((rows, n), "float16"),
        sizes: T.Tensor((groups,), "int32"),
        offsets: T.Tensor((groups,), "int32"),
    ):
        with T.Kernel(T.ceildiv(n, block_n), tiles, threads=threads) as (col_tile, row_tile):
            prefix = T.alloc_shared((groups + 1,), "int32")
            low = T.alloc_local((1,), "int32")
            high = T.alloc_local((1,), "int32")
            index = T.alloc_local((1,), "int32")
            row = T.alloc_local((1,), "int32")
            left = T.alloc_shared((block_m, block_k), "float16")
            right = T.alloc_shared((block_k, block_n), "float16")
            accum = T.alloc_fragment((block_m, block_n), "float32")
            tiling.cumsum(sizes, prefix)
            if row_tile < prefix[groups]:
                tiling.decode(row_tile, prefix, low, high, index, row)
                group = index[0]
                m_start = offsets[group] + row[0]
                n_start = col_tile * block_n
                remaining = sizes[group] - row[0]
                T.clear(accum)
                for step in T.Pipelined(T.ceildiv(k, block_k), num_stages=stages):
                    T.tma_copy(
                        a[m_start, step * block_k],
                        left,
                        inner_cache_policy="cache_persist",
                        outer_cache_policy="cache_persist",
                    )
                    T.tma_copy(b[group, step * block_k, n_start], right)
                    T.gemm(left, right, accum, policy=GemmWarpPolicy.Square)
                for row_offset, col_offset in T.Parallel(block_m, block_n):
                    if row_offset < remaining and n_start + col_offset < n:
                        out[m_start + row_offset, n_start + col_offset] = accum[
                            row_offset, col_offset
                        ]

    return main
