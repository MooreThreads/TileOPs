import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def prepare(batch, heads, seq_len, chunk_size, dim_k, dim_v, dtype):
    @tilelang.jit(out_idx=[-4, -3, -2, -1])
    def build(threads):
        @T.prim_func
        def main(
            k: T.Tensor((batch, heads, seq_len, dim_k), dtype),
            v: T.Tensor((batch, heads, seq_len, dim_v), dtype),
            beta: T.Tensor((batch, heads, seq_len), dtype),
            aw: T.Tensor((batch, heads, seq_len, chunk_size), dtype),
            au: T.Tensor((batch, heads, seq_len, chunk_size), dtype),
            w: T.Tensor((batch, heads, seq_len, dim_k), dtype),
            u: T.Tensor((batch, heads, seq_len, dim_v), dtype),
        ):
            with T.Kernel(batch, heads, seq_len // chunk_size, threads=threads) as (bid, hid, cid):
                keys = T.alloc_shared((chunk_size, dim_k), dtype)
                weights = T.alloc_shared((chunk_size,), dtype)
                matrix = T.alloc_shared((chunk_size, chunk_size), "float32")
                inverse = T.alloc_shared((chunk_size, chunk_size), "float32")
                base = cid * chunk_size
                T.copy(k[bid, hid, base : base + chunk_size, :], keys)
                T.copy(beta[bid, hid, base : base + chunk_size], weights)
                for row, col in T.Parallel(chunk_size, chunk_size):
                    dot = T.alloc_var("float32", 0)
                    for channel in T.serial(dim_k):
                        dot += T.cast(keys[row, channel], "float32") * T.cast(
                            keys[col, channel], "float32"
                        )
                    matrix[row, col] = T.if_then_else(
                        row > col, -dot * T.cast(weights[row], "float32"), T.float32(0)
                    )
                    inverse[row, col] = T.if_then_else(row == col, T.float32(1), T.float32(0))
                for row in T.serial(chunk_size):
                    for col in T.Parallel(chunk_size):
                        if col < row:
                            value = T.alloc_var("float32", 0)
                            for middle in T.serial(row):
                                value += matrix[row, middle] * inverse[middle, col]
                            inverse[row, col] = value
                    T.sync_threads()
                for row, col in T.Parallel(chunk_size, chunk_size):
                    aw[bid, hid, base + row, col] = T.cast(inverse[row, col], dtype)
                    au[bid, hid, base + row, col] = T.cast(inverse[row, col], dtype)
                for row, channel in T.Parallel(chunk_size, dim_k):
                    value = T.alloc_var("float32", 0)
                    for middle in T.serial(chunk_size):
                        value += (
                            inverse[row, middle]
                            * T.cast(keys[middle, channel], "float32")
                            * T.cast(weights[middle], "float32")
                        )
                    w[bid, hid, base + row, channel] = T.cast(value, dtype)
                for row, channel in T.Parallel(chunk_size, dim_v):
                    value = T.alloc_var("float32", 0)
                    for middle in T.serial(chunk_size):
                        value += (
                            inverse[row, middle]
                            * T.cast(v[bid, hid, base + middle, channel], "float32")
                            * T.cast(weights[middle], "float32")
                        )
                    u[bid, hid, base + row, channel] = T.cast(value, dtype)

        return main

    return build
