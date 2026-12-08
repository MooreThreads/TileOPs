"""Square C2C FFT axes with coalesced loads and register butterflies."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from tileops.musa.kernels.fft.radix_layout import reverse_digits


@lru_cache(maxsize=32)
def coalesced_axis(batch: int, radix_bits: int, transforms: int, first_axis: bool):
    radix = 1 << radix_bits
    axis, length = radix**2, radix**4

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_async_copy": False})
    def build():
        @T.macro
        def butterfly(values, roots):
            for level in T.unroll(radix_bits):
                half = 1 << level
                for pair in T.unroll(radix // 2):
                    low = (pair // half) * (2 * half) + pair % half
                    high = low + half
                    root = pair % half * (length // (2 * half))
                    real = T.alloc_var("float32", values[high, 0])
                    imag = T.alloc_var("float32", values[high, 1])
                    if root == length // 4:
                        real = values[high, 1]
                        imag = -values[high, 0]
                    elif root != 0:
                        wr, wi = roots[root, 0], roots[root, 1]
                        real = values[high, 0] * wr - values[high, 1] * wi
                        imag = values[high, 0] * wi + values[high, 1] * wr
                    values[high, 0] = values[low, 0] - real
                    values[high, 1] = values[low, 1] - imag
                    values[low, 0] = values[low, 0] + real
                    values[low, 1] = values[low, 1] + imag

        @T.prim_func
        def main(
            source: T.Tensor((batch, length, 2), "float32"),
            roots: T.Tensor((length, 2), "float32"),
            output: T.Tensor((batch, length, 2), "float32"),
        ):
            with T.Kernel(batch, axis // transforms, threads=radix * transforms) as (row, block):
                shared = T.alloc_shared((2, radix, radix, transforms), "float32")
                values = T.alloc_local((radix, 2), "float32")
                lane = T.get_thread_binding()
                col = lane % transforms if first_axis else lane // radix
                residue = lane // transforms if first_axis else lane % radix
                group = block * transforms + col
                for index in T.unroll(radix):
                    reverse = reverse_digits(index, 1, radix_bits)
                    point = residue + reverse * radix
                    if first_axis:
                        for component in T.vectorized(2):
                            values[index, component] = source[row, point * axis + group, component]
                    else:
                        wr, wi = roots[point * group, 0], roots[point * group, 1]
                        real = source[row, group * axis + point, 0]
                        imag = source[row, group * axis + point, 1]
                        values[index, 0] = real * wr - imag * wi
                        values[index, 1] = real * wi + imag * wr
                butterfly(values, roots)
                for digit in T.unroll(radix):
                    root = residue * digit * (length // axis)
                    wr, wi = roots[root, 0], roots[root, 1]
                    real, imag = values[digit, 0], values[digit, 1]
                    bank = (digit + residue) % radix
                    shared[0, digit, bank, col] = real if digit == 0 else real * wr - imag * wi
                    shared[1, digit, bank, col] = imag if digit == 0 else real * wi + imag * wr
                T.sync_threads()

                col_out = lane % transforms
                digit_out = lane // transforms
                group_out = block * transforms + col_out
                for index in T.unroll(radix):
                    reverse = reverse_digits(index, 1, radix_bits)
                    bank = (digit_out + reverse) % radix
                    values[index, 0] = shared[0, digit_out, bank, col_out]
                    values[index, 1] = shared[1, digit_out, bank, col_out]
                butterfly(values, roots)
                for index in T.unroll(radix):
                    frequency = index * radix + digit_out
                    for component in T.vectorized(2):
                        output[row, frequency * axis + group_out, component] = values[
                            index, component
                        ]

        return main

    return build()
