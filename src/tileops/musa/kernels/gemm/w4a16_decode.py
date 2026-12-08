"""Split-K W4A16 GEMV for the in-tree repacked weight layout."""

import tilelang
import tilelang.language as T


def w4a16_pair_decode(m: int, n: int, k: int):
    rows_per_half_warp = 2
    block_rows = 8 * rows_per_half_warp

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={"tl.disable_warp_specialized": True},
        compile_flags=["-O3"],
    )
    def build():
        @T.prim_func
        def main(
            a: T.Tensor((m, k), "float16"),
            packed: T.Tensor((n, k // 8), "uint32"),
            scale: T.Tensor((n, k // 128), "float16"),
            zero: T.Tensor((n, k // 128), "uint8"),
            out: T.Tensor((m, n), "float16"),
        ):
            with T.Kernel(n // block_rows, threads=128) as block:
                thread = T.get_thread_binding()
                word = thread % 16
                row = block * block_rows + thread // 16 * rows_per_half_warp
                accum = T.alloc_local((m, rows_per_half_warp, 2), "float32")
                bits = T.alloc_local((rows_per_half_warp,), "uint32")
                factors = T.alloc_local((rows_per_half_warp,), "float32")
                offsets = T.alloc_local((rows_per_half_warp,), "float32")
                activation = T.alloc_local((m, 2), "float32")
                T.clear(accum)
                for group in T.serial(k // 128):
                    for local_row in T.unroll(rows_per_half_warp):
                        bits[local_row] = packed[row + local_row, group * 16 + word]
                        factors[local_row] = T.cast(scale[row + local_row, group], "float32")
                        offsets[local_row] = T.cast(zero[row + local_row, group], "float32")
                    for pair in T.unroll(4):
                        position = group * 128 + word % 4 * 32 + pair * 8 + word // 4 * 2
                        for batch in T.unroll(m):
                            for half in T.vectorized(2):
                                activation[batch, half] = T.cast(
                                    a[batch, position + half], "float32"
                                )
                        for local_row in T.unroll(rows_per_half_warp):
                            for half in T.unroll(2):
                                value = (bits[local_row] >> (pair * 4 + half * 16)) & T.uint32(15)
                                weight = T.cast(
                                    (T.cast(value, "float32") - offsets[local_row])
                                    * factors[local_row],
                                    "float16",
                                )
                                for batch in T.unroll(m):
                                    accum[batch, local_row, half] += (
                                        T.cast(weight, "float32") * activation[batch, half]
                                    )
                for batch in T.unroll(m):
                    for local_row in T.unroll(rows_per_half_warp):
                        value = T.alloc_var(
                            "float32", init=accum[batch, local_row, 0] + accum[batch, local_row, 1]
                        )
                        for step in T.unroll(4):
                            value += T.shfl_down(value, 1 << step, width=16)
                        if word == 0:
                            out[batch, row + local_row] = T.cast(value, "float16")

        return main

    return build


def w4a16_warp_decode(m: int, n: int, k: int, dtype: str):
    @tilelang.jit(
        out_idx=[-1],
        pass_configs={"tl.disable_warp_specialized": True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        @T.prim_func
        def main(
            a: T.Tensor((m, k), dtype),
            packed: T.Tensor((n, k // 8), "uint32"),
            scale: T.Tensor((n, k // 128), dtype),
            zero: T.Tensor((n, k // 128), "uint8"),
            out: T.Tensor((m, n), dtype),
        ):
            with T.Kernel(T.ceildiv(n, 16), threads=128) as block:
                thread = T.get_thread_binding()
                lane = thread % 32
                warp = thread // 32
                word = lane % 16
                half = lane // 16
                row = block * 16 + warp * 4
                acc = T.alloc_local((m, 4), "float32")
                words = T.alloc_local((4,), "uint32")
                factors = T.alloc_local((4,), "float32")
                offsets = T.alloc_local((4,), "float32")
                for batch in T.unroll(m):
                    for r in T.unroll(4):
                        acc[batch, r] = 0
                for group in T.serial(k // 128):
                    for r in T.unroll(4):
                        if row + r < n:
                            words[r] = packed[row + r, group * 16 + word]
                            factors[r] = T.cast(scale[row + r, group], "float32")
                            offsets[r] = T.cast(zero[row + r, group], "float32")
                    for pair in T.unroll(4):
                        index = group * 128 + 2 * (16 * (word % 4) + 4 * pair + word // 4) + half
                        for r in T.unroll(4):
                            if row + r < n:
                                quant = T.cast(
                                    (words[r] >> (4 * pair + 16 * half)) & T.uint32(15), "float32"
                                )
                                weight = T.cast((quant - offsets[r]) * factors[r], dtype)
                                for batch in T.unroll(m):
                                    activation = T.cast(a[batch, index], "float32")
                                    acc[batch, r] += T.cast(weight, "float32") * activation
                for shift in T.serial(5):
                    for batch in T.unroll(m):
                        for r in T.unroll(4):
                            acc[batch, r] += T.shfl_down(acc[batch, r], 1 << shift, width=32)
                if lane == 0:
                    for batch in T.unroll(m):
                        for r in T.unroll(4):
                            if row + r < n:
                                out[batch, row + r] = T.cast(acc[batch, r], dtype)

        return main

    return build


def w4a16_decode(n: int, k: int, dtype: str):
    block_k = 512
    splits = T.ceildiv(k, block_k)

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={"tl.disable_warp_specialized": True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        @T.prim_func
        def main(
            a: T.Tensor((1, k), dtype),
            packed: T.Tensor((n, k // 8), "uint32"),
            scale: T.Tensor((n, k // 128), dtype),
            zero: T.Tensor((n, k // 128), "uint8"),
            partial: T.Tensor((n, splits), "float"),
        ):
            with T.Kernel(n, splits, threads=128) as (row, part):
                values = T.alloc_fragment((block_k,), "float")
                total = T.alloc_fragment((1,), "float")
                for index in T.Parallel(block_k):
                    pos = part * block_k + index
                    group = pos // 128
                    within = pos % 128
                    byte = within // 2
                    word = (byte % 4) * 4 + byte // 16
                    shift = 4 * (byte % 16 // 4) + 16 * (within % 2)
                    if pos < k:
                        q = T.cast(
                            (packed[row, group * 16 + word] >> shift) & T.uint32(15), "float"
                        )
                        weight = T.cast(
                            (q - T.cast(zero[row, group], "float"))
                            * T.cast(scale[row, group], "float"),
                            dtype,
                        )
                        values[index] = T.cast(a[0, pos], "float") * T.cast(weight, "float")
                    else:
                        values[index] = 0.0
                T.reduce_sum(values, total, dim=0)
                partial[row, part] = total[0]

        return main

    return build


def w4a16_decode_reduce(n: int, k: int, dtype: str):
    splits = (k + 511) // 512

    @tilelang.jit(out_idx=[-1], compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(partial: T.Tensor((n, splits), "float"), out: T.Tensor((1, n), dtype)):
            with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
                for index in T.Parallel(128):
                    row = block * 128 + index
                    if row < n:
                        value = T.alloc_var("float32", init=0)
                        for part in T.serial(splits):
                            value += partial[row, part]
                        out[0, row] = T.cast(value, dtype)

        return main

    return build
