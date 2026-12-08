import functools

import tilelang
import tilelang.language as T

from tileops._kernels.kernel_base import CompiledProgram


@functools.lru_cache(maxsize=32)
def split_projection(batch, features, hidden, history, dtype):
    panel, columns = 64, 32 if batch == 1 else 64
    panels = -(-features // panel)
    rows = 16

    @tilelang.jit(out_idx=[3])
    def project():
        @T.prim_func
        def main(
            embedding: T.Tensor((batch, features), dtype),
            weight_k: T.Tensor((features, hidden), dtype),
            weight_v: T.Tensor((features, hidden), dtype),
            partial: T.Tensor((2, batch, panels, hidden), "float32"),
        ):
            with T.Kernel(
                T.ceildiv(hidden, columns),
                panels,
                2 * T.ceildiv(batch, rows),
                threads=256 if batch == 1 else 128,
            ) as (block, split, projection):
                if batch == 1:
                    products = T.alloc_fragment((panel, columns), "float32")
                    sums = T.alloc_fragment((columns,), "float32")
                    for index, offset in T.Parallel(panel, columns):
                        depth = split * panel + index
                        col = block * columns + offset
                        products[index, offset] = 0.0
                        if depth < features and col < hidden:
                            element = T.cast(embedding[0, depth], "float32")
                            if projection == 0:
                                products[index, offset] = element * T.cast(
                                    weight_k[depth, col], "float32"
                                )
                            else:
                                products[index, offset] = element * T.cast(
                                    weight_v[depth, col], "float32"
                                )
                    T.reduce_sum(products, sums, dim=0)
                    for offset in T.Parallel(columns):
                        col = block * columns + offset
                        if col < hidden:
                            partial[projection, 0, split, col] = sums[offset]
                else:
                    token_tile = T.alloc_shared((rows, panel), dtype)
                    weight_tile = T.alloc_shared((panel, columns), dtype)
                    accum = T.alloc_fragment((rows, columns), "float32")
                    row_start = projection // 2 * rows
                    depth_start = split * panel
                    col_start = block * columns
                    for row, depth in T.Parallel(rows, panel):
                        token_tile[row, depth] = T.if_then_else(
                            row_start + row < batch and depth_start + depth < features,
                            embedding[row_start + row, depth_start + depth],
                            0,
                        )
                    if projection % 2 == 0:
                        T.copy(
                            weight_k[
                                depth_start : depth_start + panel, col_start : col_start + columns
                            ],
                            weight_tile,
                        )
                    else:
                        T.copy(
                            weight_v[
                                depth_start : depth_start + panel, col_start : col_start + columns
                            ],
                            weight_tile,
                        )
                    T.clear(accum)
                    T.gemm(token_tile, weight_tile, accum)
                    for row, col in T.Parallel(rows, columns):
                        if row_start + row < batch and col_start + col < hidden:
                            partial[projection % 2, row_start + row, split, col_start + col] = (
                                accum[row, col]
                            )

        return main

    @tilelang.jit(out_idx=[])
    def merge():
        @T.prim_func
        def main(
            partial: T.Tensor((2, batch, panels, hidden), "float32"),
            state: T.Tensor((batch, history, hidden), dtype),
            kv: T.Tensor((2, batch, hidden), "float32"),
            new_state: T.Tensor((batch, history, hidden), dtype),
        ):
            with T.Kernel(T.ceildiv(hidden, 128), batch, threads=128) as (block, row):
                for offset in T.Parallel(128):
                    col = block * 128 + offset
                    if col < hidden:
                        key = T.alloc_var("float32", init=0.0)
                        value = T.alloc_var("float32", init=0.0)
                        for split in T.serial(panels):
                            key += partial[0, row, split, col]
                            value += partial[1, row, split, col]
                        kv[0, row, col] = key
                        kv[1, row, col] = value
                        for position in T.serial(history - 1):
                            new_state[row, position, col] = state[row, position + 1, col]

        return main

    project_program, merge_program = CompiledProgram(project()), CompiledProgram(merge())

    def run(embedding, weight_k, weight_v, state, kv, new_state):
        merge_program(project_program(embedding, weight_k, weight_v), state, kv, new_state)

    return run
