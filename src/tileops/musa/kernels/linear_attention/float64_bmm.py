"""FP64 tiled matrix products for MUSA numerical reference compatibility."""

from functools import lru_cache

import tilelang
import tilelang.language as T


@lru_cache(maxsize=64)
def float64_bmm_kernel(batch: int, rows: int, reduction: int, columns: int):
    @tilelang.jit(out_idx=[], target="musa")
    def build():
        @T.prim_func
        def main(
            left: T.Tensor((batch, rows, reduction), "float64"),
            right: T.Tensor((batch, reduction, columns), "float64"),
            output: T.Tensor((batch, rows, columns), "float64"),
        ):
            with T.Kernel(batch, T.ceildiv(rows, 8), T.ceildiv(columns, 32), threads=128) as (
                b,
                mi,
                ni,
            ):
                a = T.alloc_shared((8, 32), "float64")
                c = T.alloc_shared((32, 32), "float64")
                accum = T.alloc_fragment((8, 32), "float64")
                T.clear(accum)
                for block in T.serial(T.ceildiv(reduction, 32)):
                    for i, k in T.Parallel(8, 32):
                        a[i, k] = T.if_then_else(
                            (mi * 8 + i < rows) & (block * 32 + k < reduction),
                            left[b, mi * 8 + i, block * 32 + k],
                            T.float64(0),
                        )
                    for k, j in T.Parallel(32, 32):
                        c[k, j] = T.if_then_else(
                            (block * 32 + k < reduction) & (ni * 32 + j < columns),
                            right[b, block * 32 + k, ni * 32 + j],
                            T.float64(0),
                        )
                    for k in T.serial(32):
                        for i, j in T.Parallel(8, 32):
                            accum[i, j] += a[i, k] * c[k, j]
                for i, j in T.Parallel(8, 32):
                    if (mi * 8 + i < rows) & (ni * 32 + j < columns):
                        output[b, mi * 8 + i, ni * 32 + j] = accum[i, j]

        return main

    return build()
