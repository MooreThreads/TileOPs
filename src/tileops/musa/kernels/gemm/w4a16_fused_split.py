import tilelang
import tilelang.language as T

from tileops._csrc import csrc_include


def w4a16_fused_split(
    m: int,
    n: int,
    k: int,
    dtype: str,
    block_m: int = 32,
    block_n: int = 64,
    splits: int = 16,
    threads: int = 256,
    atomic: bool = False,
    half2_decode: bool = False,
):
    partial_shape = (m, n) if atomic else (splits, m, n)
    compile_flags = ["-O3"]
    if half2_decode:
        compile_flags += csrc_include("w4a16_decode_pair.h", backend="musa")

    @tilelang.jit(
        out_idx=[] if atomic else [-1],
        pass_configs={"tl.disable_warp_specialized": True, "tl.disable_tma_lower": True},
        compile_flags=compile_flags,
    )
    def build():
        @T.prim_func
        def main(
            activation: T.Tensor((m, k), dtype),
            packed: T.Tensor((n, k // 8), "uint32"),
            scale: T.Tensor((n, k // 128), dtype),
            zero: T.Tensor((n, k // 128), "uint8"),
            partial: T.Tensor(partial_shape, "float32"),
        ):
            with T.Kernel(
                T.ceildiv(n, block_n), T.ceildiv(m, block_m), splits, threads=threads
            ) as (block_col, block_row, part):
                activation_shared = T.alloc_shared((block_m, 128), dtype)
                weight_shared = T.alloc_shared((block_n, 128), dtype)
                accum = T.alloc_fragment((block_m, block_n), "float32")
                thread = T.get_thread_binding()
                T.clear(accum)
                for offset in T.serial(k // 128 // splits):
                    group = part * (k // 128 // splits) + offset
                    T.copy(activation[block_row * block_m, group * 128], activation_shared)
                    for chunk in T.serial(block_n * 16 // threads):
                        packed_index = chunk * threads + thread
                        column = packed_index // 16
                        word = packed_index % 16
                        bits = packed[block_col * block_n + column, group * 16 + word]
                        factor = T.cast(scale[block_col * block_n + column, group], "float32")
                        offset_value = T.cast(zero[block_col * block_n + column, group], "float32")
                        for pair in T.unroll(4):
                            if half2_decode:
                                decoded_pair = T.call_pure_extern(
                                    "uint32",
                                    "tileops::w4_decode_pair",
                                    bits,
                                    T.reinterpret(
                                        scale[block_col * block_n + column, group + word // 16],
                                        "uint16",
                                    ),
                                    T.cast(
                                        zero[block_col * block_n + column, group + word // 16],
                                        "uint32",
                                    ),
                                    pair * 4,
                                )
                                for half in T.vectorized(2):
                                    within = word // 16 * 128 + (
                                        word % 4 * 32 + pair * 8 + (word % 16) // 4 * 2 + half
                                    )
                                    weight_shared[column, within] = T.reinterpret(
                                        T.cast(decoded_pair >> (half * 16) & 65535, "uint16"), dtype
                                    )
                            else:
                                for half in T.vectorized(2):
                                    quant = T.cast(
                                        (bits >> (4 * pair + 16 * half)) & T.uint32(15), "float32"
                                    )
                                    within = 2 * (16 * (word % 4) + 4 * pair + word // 4) + half
                                    weight_shared[column, within] = T.cast(
                                        (quant - offset_value) * factor, dtype
                                    )
                    T.gemm(activation_shared, weight_shared, accum, transpose_B=True)
                if atomic:
                    for row, col in T.Parallel(block_m, block_n):
                        if block_row * block_m + row < m and block_col * block_n + col < n:
                            T.atomic_add(
                                partial[block_row * block_m + row, block_col * block_n + col],
                                accum[row, col],
                            )
                else:
                    T.copy(accum, partial[part, block_row * block_m, block_col * block_n])

        return main

    return build


def w4a16_atomic_cast(m: int, n: int, dtype: str):
    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(partial: T.Tensor((m * n,), "float32"), out: T.Tensor((m * n,), dtype)):
            with T.Kernel(T.ceildiv(m * n, 1024), threads=256) as block:
                for index in T.Parallel(1024):
                    pos = block * 1024 + index
                    if pos < m * n:
                        out[pos] = T.cast(partial[pos], dtype)

        return main

    return build


def w4a16_fused_split_reduce(
    m: int, n: int, dtype: str, splits: int = 16, *, padded_m: int | None = None
):
    partial_m = m if padded_m is None else padded_m

    @tilelang.jit(out_idx=[-1], compile_flags=["-O3"])
    def build():
        @T.prim_func
        def main(
            partial: T.Tensor((splits, partial_m, n), "float32"), out: T.Tensor((m, n), dtype)
        ):
            with T.Kernel(T.ceildiv(m * n, 256), threads=256) as block:
                for index in T.Parallel(256):
                    pos = block * 256 + index
                    if pos < m * n:
                        value = T.alloc_var("float32", init=0)
                        for part in T.serial(splits):
                            value += partial[part, pos // n, pos % n]
                        out[pos // n, pos % n] = T.cast(value, dtype)

        return main

    return build


def w4a16_pad_rows(m: int, k: int, block_m: int):
    @tilelang.jit(out_idx=[-1], compile_flags=["-O3"])
    def build():
        @T.prim_func
        def main(
            activation: T.Tensor((m, k), "float16"), padded: T.Tensor((block_m, k), "float16")
        ):
            with T.Kernel(T.ceildiv(block_m * k, 512), threads=256) as block:
                for index in T.Parallel(512):
                    pos = block * 512 + index
                    if pos < block_m * k:
                        padded[pos // k, pos % k] = T.if_then_else(
                            pos < m * k, activation[T.min(pos // k, m - 1), pos % k], T.float16(0)
                        )

        return main

    return build
