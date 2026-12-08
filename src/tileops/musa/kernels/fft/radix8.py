"""Radix-8 DIF with one complex64 transform per CTA."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from tileops.musa.kernels.fft.radix_layout import reverse_digits


@lru_cache(maxsize=16)
def fft_radix8(batch: int, stages: int):
    radix_bits = 3
    radix = 1 << radix_bits
    length = 1 << (stages * radix_bits)
    threads = length // radix

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_async_copy": False})
    def build():
        @T.macro
        def stage(shared, source, roots, output, row, span, first, last):
            if not first:
                T.sync_threads()
            for lane in T.Parallel(threads):
                group = reverse_digits(lane, radix_bits, stages - 1) if last else lane
                residue = group % span
                start = group // span * (radix * span) + residue
                values = T.alloc_local((radix, 2), "float32")
                for index in T.unroll(radix):
                    reverse = (index & 1) * 4 + (index & 2) + (index & 4) // 4
                    offset = start + reverse * span
                    if first:
                        for component in T.vectorized(2):
                            values[index, component] = source[row, offset, component]
                    else:
                        for component in T.vectorized(2):
                            values[index, component] = shared[offset, component]

                for level in T.unroll(3):
                    half = 1 << level
                    for pair in T.unroll(radix // 2):
                        low = pair // half * (2 * half) + pair % half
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
                        values[low, 0] += real
                        values[low, 1] += imag

                for digit in T.unroll(radix):
                    if last:
                        for component in T.vectorized(2):
                            output[row, digit * threads + lane, component] = values[
                                digit, component
                            ]
                    else:
                        offset = start + digit * span
                        root = residue * digit * (length // (radix * span))
                        wr, wi = roots[root, 0], roots[root, 1]
                        result_r, result_i = values[digit, 0], values[digit, 1]
                        shared[offset, 0] = (
                            result_r if digit == 0 else result_r * wr - result_i * wi
                        )
                        shared[offset, 1] = (
                            result_i if digit == 0 else result_r * wi + result_i * wr
                        )

        def emit_stages(shared, source, roots, output, row):
            for step in range(stages):
                span = 1 << ((stages - 1 - step) * radix_bits)
                stage(shared, source, roots, output, row, span, step == 0, step == stages - 1)

        @T.prim_func
        def main(
            source: T.Tensor((batch, length, 2), "float32"),
            roots: T.Tensor((length, 2), "float32"),
            output: T.Tensor((batch, length, 2), "float32"),
        ):
            with T.Kernel(batch, threads=threads) as block:
                row = block if batch > 1 else 0
                shared = T.alloc_shared((length, 2), "float32")
                emit_stages(shared, source, roots, output, row)

        return main

    return build()
