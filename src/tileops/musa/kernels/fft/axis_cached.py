"""Square complex128 FFT axes with CTA-local twiddle caching."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from tileops.musa.kernels.fft.radix_layout import reverse_digits


@T.macro
def _butterfly_level(values, roots, radix, axis, half):
    for pair in T.unroll(radix // 2, explicit=True):
        low = pair // half * (2 * half) + pair % half
        high = low + half
        root = pair % half * (axis // (2 * half))
        real = T.alloc_var("float64", values[high, 0])
        imag = T.alloc_var("float64", values[high, 1])
        if root == axis // 4:
            real = values[high, 1]
            imag = -values[high, 0]
        elif root == axis // 8:
            real = (values[high, 0] + values[high, 1]) * T.float64(0.7071067811865476)
            imag = (values[high, 1] - values[high, 0]) * T.float64(0.7071067811865476)
        elif root == 3 * axis // 8:
            real = (values[high, 1] - values[high, 0]) * T.float64(0.7071067811865476)
            imag = -(values[high, 0] + values[high, 1]) * T.float64(0.7071067811865476)
        elif root != 0:
            wr, wi = roots[root, 0], roots[root, 1]
            real = values[high, 0] * wr - values[high, 1] * wi
            imag = values[high, 0] * wi + values[high, 1] * wr
        values[high, 0] = values[low, 0] - real
        values[high, 1] = values[low, 1] - imag
        values[low, 0] = values[low, 0] + real
        values[low, 1] = values[low, 1] + imag


@lru_cache(maxsize=32)
def cached_axis(batch: int, radix_bits: int, cols: int, first_axis: bool):
    """Expand local butterflies in TIR so value indices become constants before device compilation."""
    radix = 1 << radix_bits
    axis, length = radix**2, radix**4

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_async_copy": False})
    def build():
        @T.macro
        def butterfly(values, roots):
            for level in T.unroll(radix_bits, explicit=True):
                _butterfly_level(values, roots, radix, axis, 1 << level)

        @T.prim_func
        def main(
            source: T.Tensor((batch, length, 2), "float64"),
            table: T.Tensor((length + axis // 2, 2), "float64"),
            output: T.Tensor((batch, length, 2), "float64"),
        ):
            with T.Kernel(batch, axis // cols, threads=radix * cols) as (row, block):
                shared = T.alloc_shared((radix, radix, cols, 2), "float64")
                roots = T.alloc_shared((axis // 2, 2), "float64")
                values = T.alloc_local((radix, 2), "float64")
                for root in T.Parallel(axis // 2):
                    for component in T.vectorized(2):
                        roots[root, component] = table[length + root, component]
                T.sync_threads()

                lane = T.get_thread_binding()
                col = lane % cols if first_axis else lane // radix
                residue = lane // cols if first_axis else lane % radix
                group = block * cols + col
                for index in T.unroll(radix, explicit=True):
                    reverse = reverse_digits(index, 1, radix_bits)
                    point = residue + reverse * radix
                    address = point * axis + group if first_axis else group * axis + point
                    for component in T.vectorized(2):
                        values[index, component] = source[row, address, component]
                    if not first_axis:
                        real, imag = values[index, 0], values[index, 1]
                        values[index, 0] = real * table[address, 0] - imag * table[address, 1]
                        values[index, 1] = real * table[address, 1] + imag * table[address, 0]
                butterfly(values, roots)

                for digit in T.unroll(radix, explicit=True):
                    root = residue * digit
                    angle = root % (axis // 2)
                    wr, wi = roots[angle, 0], roots[angle, 1]
                    signed_r = T.if_then_else(root < axis // 2, wr, -wr)
                    signed_i = T.if_then_else(root < axis // 2, wi, -wi)
                    real, imag = values[digit, 0], values[digit, 1]
                    shared[digit, residue ^ digit, col, 0] = (
                        real if digit == 0 else real * signed_r - imag * signed_i
                    )
                    shared[digit, residue ^ digit, col, 1] = (
                        imag if digit == 0 else real * signed_i + imag * signed_r
                    )
                T.sync_threads()

                col_out = lane % cols
                digit_out = lane // cols
                group_out = block * cols + col_out
                for index in T.unroll(radix, explicit=True):
                    reverse = reverse_digits(index, 1, radix_bits)
                    for component in T.unroll(2, explicit=True):
                        values[index, component] = shared[
                            digit_out, reverse ^ digit_out, col_out, component
                        ]
                butterfly(values, roots)

                for index in T.unroll(radix, explicit=True):
                    frequency = index * radix + digit_out
                    for component in T.vectorized(2):
                        output[row, frequency * axis + group_out, component] = values[
                            index, component
                        ]

        return main

    return build()
