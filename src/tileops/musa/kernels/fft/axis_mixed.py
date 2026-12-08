"""Mixed-radix axes with one shared exchange between thread-local FFTs."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from tileops.musa.kernels.fft.radix_layout import reverse_digits


@T.macro
def _butterfly(values, roots, bits, length):
    for level in T.unroll(bits, explicit=True):
        half = 1 << level
        for pair in T.unroll((1 << bits) // 2, explicit=True):
            low = (pair // half) * (2 * half) + pair % half
            high = low + half
            root = pair % half * (length // (2 * half))
            real = T.alloc_var("float32", values[high, 0])
            imag = T.alloc_var("float32", values[high, 1])
            if root == length // 4:
                real = values[high, 1]
                imag = -values[high, 0]
            elif root != 0:
                wr = roots[root, 0]
                wi = roots[root, 1]
                real = values[high, 0] * wr - values[high, 1] * wi
                imag = values[high, 0] * wi + values[high, 1] * wr
            values[high, 0] = values[low, 0] - real
            values[high, 1] = values[low, 1] - imag
            values[low, 0] = values[low, 0] + real
            values[low, 1] = values[low, 1] + imag


@lru_cache(maxsize=64)
def mixed_axis(axis_bits: int, inner_bits: int, cols: int, first_axis: bool):
    outer_bits = axis_bits - inner_bits
    inner, outer, axis = 1 << inner_bits, 1 << outer_bits, 1 << axis_bits
    threads = max(inner, outer) * cols
    length = axis * axis

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_async_copy": False})
    def build():
        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            source: T.Tensor((batch, length, 2), "float32"),
            twiddle: T.Tensor((length, 2), "float32"),
            output: T.Tensor((batch, length, 2), "float32"),
        ):
            with T.Kernel(batch, axis // cols, threads=threads) as (row, block):
                exchange = T.alloc_shared((2, inner, outer, cols), "float32")
                initial = T.alloc_local((inner, 2), "float32")
                final = T.alloc_local((outer, 2), "float32")
                lane = T.get_thread_binding()
                col = lane % cols if first_axis else lane // outer
                residue = lane // cols if first_axis else lane % outer
                group = block * cols + col
                if lane < cols * outer:
                    for index in T.unroll(inner, explicit=True):
                        point = residue + reverse_digits(index, 1, inner_bits) * outer
                        address = point * axis + group if first_axis else group * axis + point
                        for component in T.vectorized(2):
                            initial[index, component] = source[row, address, component]
                        if not first_axis:
                            real = initial[index, 0]
                            imag = initial[index, 1]
                            wr = twiddle[point * group, 0]
                            wi = twiddle[point * group, 1]
                            initial[index, 0] = real * wr - imag * wi
                            initial[index, 1] = real * wi + imag * wr
                    _butterfly(initial, twiddle, inner_bits, length)
                    for digit in T.unroll(inner, explicit=True):
                        root = residue * digit * axis
                        real = initial[digit, 0]
                        imag = initial[digit, 1]
                        slot = residue ^ (digit % outer)
                        if digit == 0:
                            exchange[0, digit, slot, col] = real
                            exchange[1, digit, slot, col] = imag
                        else:
                            wr = twiddle[root, 0]
                            wi = twiddle[root, 1]
                            exchange[0, digit, slot, col] = real * wr - imag * wi
                            exchange[1, digit, slot, col] = real * wi + imag * wr
                T.sync_threads()

                col_out = lane % cols
                digit_out = lane // cols
                group_out = block * cols + col_out
                if lane < cols * inner:
                    for index in T.unroll(outer, explicit=True):
                        slot = reverse_digits(index, 1, outer_bits) ^ (digit_out % outer)
                        final[index, 0] = exchange[0, digit_out, slot, col_out]
                        final[index, 1] = exchange[1, digit_out, slot, col_out]
                    _butterfly(final, twiddle, outer_bits, length)
                    for index in T.unroll(outer, explicit=True):
                        frequency = index * inner + digit_out
                        for component in T.vectorized(2):
                            output[row, frequency * axis + group_out, component] = final[
                                index, component
                            ]

        return main

    return build()
