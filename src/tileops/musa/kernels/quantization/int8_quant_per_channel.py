"""Fused row-wise INT8 quantization on MUSA."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.quantization.int8_codes import SCALE_UP, SMALL_SCALE, abs_bits, quantize


@functools.lru_cache(maxsize=32)
def int8_quant_per_channel(rows: int, cols: int, dtype: str):
    width = max(128, 1 << (cols - 1).bit_length())
    threads = max(128, min(512, width // 32))

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((rows, cols), dtype),
            q: T.Tensor((rows, cols), "int8"),
            scale: T.Tensor((rows,), "float32"),
        ):
            with T.Kernel(rows, threads=threads) as row:
                values = T.alloc_fragment((width,), "float32")
                magnitudes = T.alloc_fragment((width,), "int32")
                maximum = T.alloc_fragment((1,), "int32")
                scales = T.alloc_fragment((1,), "float32")
                factors = T.alloc_fragment((1,), "float32")
                divisors = T.alloc_fragment((1,), "float32")
                reciprocals = T.alloc_fragment((1,), "float32")
                for col in T.Parallel(width):
                    values[col] = T.if_then_else(
                        col < cols, T.cast(x[row, col], "float32"), T.float32(0)
                    )
                    magnitudes[col] = abs_bits(values[col])
                T.reduce_max(magnitudes, maximum, dim=0)
                magnitude = T.reinterpret(maximum[0], "float32")
                scales[0] = T.if_then_else(
                    magnitude > 0, T.ieee_fdiv(magnitude, T.float32(127)), T.float32(1)
                )
                scale[row] = scales[0]
                factors[0] = T.if_then_else(
                    (scales[0] > 0) & (scales[0] < T.float32(SMALL_SCALE)),
                    T.float32(SCALE_UP),
                    T.float32(1),
                )
                divisors[0] = T.if_then_else(scales[0] > 0, scales[0] * factors[0], T.float32(1))
                reciprocals[0] = T.ieee_frcp(divisors[0])
                if maximum[0] > T.int32(0x7F800000):
                    for col in T.Parallel(width):
                        if col < cols:
                            value = values[col]
                            clamped = T.if_then_else(
                                value == value,
                                T.clamp(value, T.float32(-127), T.float32(127)),
                                T.float32(0),
                            )
                            q[row, col] = T.cast(
                                T.reinterpret(clamped + T.float32(12582912), "int32"), "int8"
                            )
                elif maximum[0] == T.int32(0x7F800000):
                    for col in T.Parallel(width):
                        if col < cols:
                            q[row, col] = T.int8(0)
                elif scales[0] >= T.float32(SMALL_SCALE):
                    for col in T.Parallel(width):
                        if col < cols:
                            q[row, col] = quantize(values[col], scales[0], reciprocals[0], True)
                else:
                    for col in T.Parallel(width):
                        if col < cols:
                            q[row, col] = T.if_then_else(
                                scales[0] == 0,
                                T.if_then_else(
                                    values[col] > 0,
                                    T.int8(127),
                                    T.if_then_else(values[col] < 0, T.int8(-127), T.int8(0)),
                                ),
                                quantize(
                                    values[col] * factors[0], divisors[0], reciprocals[0], True
                                ),
                            )

        return main

    return build()
