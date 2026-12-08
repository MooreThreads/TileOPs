"""MUSA SmoothQuant with the original smoothing and scale rounding."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.quantization.int8_codes import SMALL_SCALE, abs_bits, quantize


@functools.lru_cache(maxsize=32)
def smooth_reciprocals(cols: int):
    @tilelang.jit(out_idx=[1], target="musa")
    def build():
        @T.prim_func
        def main(smooth: T.Tensor((cols,), "float32"), inverse: T.Tensor((cols,), "float32")):
            with T.Kernel(T.ceildiv(cols, 256), threads=128) as block:
                for offset in T.Parallel(256):
                    col = block * 256 + offset
                    if col < cols:
                        divisor = smooth[col]
                        magnitude = T.abs(divisor)
                        inverse[col] = T.if_then_else(
                            (magnitude >= T.float32(2.0**-30)) & (magnitude <= T.float32(2.0**30)),
                            T.ieee_frcp(divisor),
                            T.float32(0),
                        )

        return main

    return build()


@T.macro
def certified_smoothing(values, col, numerator, divisor, inverse):
    """Accept only strictly inside the closest FP32 rounding midpoint."""
    reciprocal = inverse[col]
    magnitude = T.abs(numerator)
    if (reciprocal != 0) & (magnitude >= T.float32(2.0**-60)) & (magnitude <= T.float32(2.0**60)):
        candidate = numerator * reciprocal
        residual = T.ieee_fmaf(candidate, divisor, -numerator)
        candidate = T.ieee_fmaf(-residual, reciprocal, candidate)
        bits = abs_bits(candidate)
        exponent = bits & T.int32(0x7F800000)
        shift = T.if_then_else(bits == exponent, T.int32(25 << 23), T.int32(24 << 23))
        radius = T.reinterpret(exponent - shift, "float32") * T.abs(divisor)
        residual = T.ieee_fmaf(candidate, divisor, -numerator)
        if T.abs(residual) < radius:
            values[col] = candidate
        else:
            values[col] = T.ieee_fdiv(numerator, divisor)
    elif (magnitude == 0) & (reciprocal != 0):
        values[col] = numerator * reciprocal
    else:
        values[col] = T.ieee_fdiv(numerator, divisor)


@functools.lru_cache(maxsize=32)
def smooth_quant_rows(rows: int, cols: int, dtype: str, threads: int):
    width = max(128, 1 << (cols - 1).bit_length())

    @tilelang.jit(out_idx=[], target="musa")
    def build():
        @T.prim_func
        def main(
            source: T.Tensor((rows, cols), dtype),
            smooth: T.Tensor((cols,), "float32"),
            inverse: T.Tensor((cols,), "float32"),
            codes: T.Tensor((rows, cols), "int8"),
            scales: T.Tensor((rows,), "float32"),
        ):
            with T.Kernel(rows, threads=threads) as row:
                values = T.alloc_fragment((width,), "float32")
                magnitudes = T.alloc_fragment((width,), "int32")
                maximum = T.alloc_fragment((1,), "int32")
                scale = T.alloc_fragment((1,), "float32")
                for col in T.Parallel(width):
                    if col < cols:
                        certified_smoothing(
                            values,
                            col,
                            T.cast(source[row, col], "float32"),
                            smooth[col],
                            inverse,
                        )
                    else:
                        values[col] = T.float32(0)
                    magnitudes[col] = abs_bits(values[col])
                T.reduce_max(magnitudes, maximum, dim=0)
                peak = T.reinterpret(maximum[0], "float32")
                scale[0] = T.if_then_else(peak > 0, T.ieee_fdiv(peak, T.float32(127)), T.float32(1))
                scales[row] = scale[0]
                if (scale[0] >= T.float32(SMALL_SCALE)) & (maximum[0] < T.int32(0x7F800000)):
                    reciprocal = T.ieee_frcp(scale[0])
                    for col in T.Parallel(width):
                        if col < cols:
                            codes[row, col] = quantize(values[col], scale[0], reciprocal)
                else:
                    for col in T.Parallel(width):
                        if col < cols:
                            quotient = T.ieee_fdiv(values[col], scale[0])
                            clipped = T.clamp(quotient, T.float32(-127), T.float32(127))
                            codes[row, col] = T.cast(
                                T.reinterpret(clipped + T.float32(12582912), "int32"), "int8"
                            )

        return main

    program = build()
    reciprocal_program = smooth_reciprocals(cols)

    def run(source, smooth, codes, scales):
        inverse = reciprocal_program(smooth)
        program(source, smooth, inverse, codes, scales)

    return run
