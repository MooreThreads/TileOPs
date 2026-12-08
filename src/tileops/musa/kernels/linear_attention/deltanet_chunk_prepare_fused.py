import functools

import tilelang
import tilelang.language as T

DIAGONAL_TILE = 16
SOLVE_TILE = 4 * DIAGONAL_TILE


@functools.lru_cache(maxsize=32)
def fused_block_prepare(batch, heads, length, dim_k, dim_v, dtype):
    tile = SOLVE_TILE
    diag_tile = DIAGONAL_TILE

    @tilelang.jit(out_idx=[-4, -3, -2, -1], compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def prepare(
            k: T.Tensor((batch, heads, length, dim_k), dtype),
            v: T.Tensor((batch, heads, length, dim_v), dtype),
            beta: T.Tensor((batch, heads, length), dtype),
            aw: T.Tensor((batch, heads, length, tile), dtype),
            au: T.Tensor((batch, heads, length, tile), dtype),
            w: T.Tensor((batch, heads, length, dim_k), dtype),
            u: T.Tensor((batch, heads, length, dim_v), dtype),
        ):
            with T.Kernel(length // tile, heads, batch, threads=128) as (chunk, head, bid):
                key_a = T.alloc_shared((tile, tile), dtype)
                key_b = T.alloc_shared((tile, tile), dtype)
                beta_shared = T.alloc_shared((tile,), dtype)
                diag_coeff = T.alloc_shared((4, diag_tile, diag_tile), "float32")
                diag = T.alloc_shared((tile, tile), dtype)
                lower = T.alloc_shared((tile, tile), dtype)
                factor = T.alloc_shared((tile, tile), dtype)
                partial = T.alloc_shared((tile, tile), dtype)
                rhs = T.alloc_shared((tile, tile), dtype)
                acc = T.alloc_fragment((tile, tile), "float32")
                column = T.alloc_local((diag_tile,), "float32")
                base = chunk * tile

                T.copy(beta[bid, head, base : base + tile], beta_shared)
                T.clear(acc)
                for panel in T.serial(dim_k // tile):
                    start = panel * tile
                    for row, col in T.Parallel(tile, tile):
                        value = k[bid, head, base + row, start + col]
                        key_a[row, col] = value
                        key_b[row, col] = value
                    T.gemm(key_a, key_b, acc, transpose_B=True)

                for row, col in T.Parallel(tile, tile):
                    value = -acc[row, col] * T.cast(beta_shared[row], "float32")
                    lower[row, col] = T.if_then_else(row // diag_tile > col // diag_tile, value, 0)
                    diag[row, col] = 0
                    rhs[row, col] = 0
                    if row // diag_tile == col // diag_tile:
                        diag_coeff[row // diag_tile, row % diag_tile, col % diag_tile] = value

                T.sync_threads()
                lane = T.get_thread_binding()
                if lane < tile:
                    block = lane // diag_tile
                    diag_col = lane % diag_tile
                    for row in T.unroll(diag_tile):
                        result = T.alloc_var("float32", 0)
                        for previous in T.unroll(row):
                            result += diag_coeff[block, row, previous] * column[previous]
                        column[row] = T.if_then_else(row == diag_col, T.float32(1), result)
                        diag[block * diag_tile + row, lane] = column[row]
                        rhs[block * diag_tile + row, lane] = column[row]

                T.clear(acc)
                T.gemm(lower, rhs, acc)
                T.copy(acc, factor)
                T.copy(acc, rhs)
                T.copy(diag, acc)
                T.gemm(diag, rhs, acc)
                T.copy(acc, partial)
                T.clear(acc)
                T.gemm(factor, rhs, acc)
                T.copy(acc, rhs)
                T.copy(partial, acc)
                T.gemm(partial, rhs, acc)
                for row, col in T.Parallel(tile, tile):
                    inverse = T.cast(acc[row, col], dtype)
                    aw[bid, head, base + row, col] = inverse
                    au[bid, head, base + row, col] = inverse
                    lower[row, col] = inverse

                for panel in T.serial(dim_k // tile):
                    start = panel * tile
                    for row, col in T.Parallel(tile, tile):
                        rhs[row, col] = T.cast(
                            k[bid, head, base + row, start + col], "float32"
                        ) * T.cast(beta_shared[row], "float32")
                    T.clear(acc)
                    T.gemm(lower, rhs, acc)
                    T.copy(acc, w[bid, head, base : base + tile, start : start + tile])

                for panel in T.serial(dim_v // tile):
                    start = panel * tile
                    for row, col in T.Parallel(tile, tile):
                        rhs[row, col] = T.cast(
                            v[bid, head, base + row, start + col], "float32"
                        ) * T.cast(beta_shared[row], "float32")
                    T.clear(acc)
                    T.gemm(lower, rhs, acc)
                    T.copy(acc, u[bid, head, base : base + tile, start : start + tile])

        return prepare

    return build()
