import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def grouped_gemv(groups, n, k, ab_dtype, cd_dtype):
    @tilelang.jit(
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    def build(block_m, block_n, block_k, num_stages, threads):
        rows = T.dynamic("rows")
        tile_n, tile_k = 64, 128

        @T.prim_func
        def main(
            data: T.Tensor((rows, k), ab_dtype),
            weight: T.Tensor((groups, n, k), ab_dtype),
            layout: T.Tensor((groups,), "int32"),
            output: T.Tensor((rows, n), cd_dtype),
        ):
            with T.Kernel(T.ceildiv(n, tile_n), rows, threads=128) as (col_tile, row):
                expert = T.alloc_var("int32", groups)
                for index in T.serial(groups):
                    if (expert == groups) & (row < layout[index]):
                        expert = index
                accum = T.alloc_fragment((tile_n, tile_k), "float32")
                result = T.alloc_fragment((tile_n,), "float32")
                T.clear(accum)
                if expert < groups:
                    for reduction in T.serial(T.ceildiv(k, tile_k)):
                        for col, depth in T.Parallel(tile_n, tile_k):
                            if (col_tile * tile_n + col < n) & (reduction * tile_k + depth < k):
                                accum[col, depth] += T.cast(
                                    data[row, reduction * tile_k + depth], "float32"
                                ) * T.cast(
                                    weight[
                                        expert, col_tile * tile_n + col, reduction * tile_k + depth
                                    ],
                                    "float32",
                                )
                T.reduce_sum(accum, result, dim=1)
                for col in T.Parallel(tile_n):
                    if col_tile * tile_n + col < n:
                        output[row, col_tile * tile_n + col] = T.cast(result[col], cd_dtype)

        return main

    return build
