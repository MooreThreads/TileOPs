"""Single-CTA radix-16 DIF for batched complex128 transforms."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from tileops.musa.kernels.fft.radix_layout import reverse_digits


@lru_cache(maxsize=16)
def fft_radix16(batch: int, stages: int):
    radix_bits = 4
    radix = 1 << radix_bits
    length = 1 << (stages * radix_bits)
    threads = length // radix

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_async_copy": False})
    def build():
        @T.macro
        def stage(values, source, twiddle, output, row, stride, first, last):
            if not first:
                T.sync_threads()
            for lane in T.Parallel(length // radix):
                group = reverse_digits(lane, radix_bits, stages - 1) if last else lane
                residue = group % stride
                start = group // stride * (radix * stride) + residue
                butterfly = T.alloc_local((radix, 2), "float64")
                for index in T.unroll(radix):
                    reverse = (
                        (index & 1) * 8 + (index & 2) * 2 + (index & 4) // 2 + (index & 8) // 8
                    )
                    offset = start + reverse * stride
                    if first:
                        butterfly[index, 0] = source[row, offset, 0]
                        butterfly[index, 1] = source[row, offset, 1]
                    else:
                        butterfly[index, 0] = values[offset, 0]
                        butterfly[index, 1] = values[offset, 1]

                for level in T.unroll(4):
                    half = 1 << level
                    for pair in T.unroll(radix // 2):
                        low = pair // half * (2 * half) + pair % half
                        high = low + half
                        root = pair % half * (length // (2 * half))
                        left_r = T.alloc_var("float64", butterfly[low, 0])
                        left_i = T.alloc_var("float64", butterfly[low, 1])
                        right_r = T.alloc_var("float64", butterfly[high, 0])
                        right_i = T.alloc_var("float64", butterfly[high, 1])
                        wr, wi = twiddle[root, 0], twiddle[root, 1]
                        prod_r = T.alloc_var(
                            "float64",
                            T.if_then_else(
                                root == 0,
                                right_r,
                                T.if_then_else(
                                    root == length // 4,
                                    right_i,
                                    right_r * wr - right_i * wi,
                                ),
                            ),
                        )
                        prod_i = T.alloc_var(
                            "float64",
                            T.if_then_else(
                                root == 0,
                                right_i,
                                T.if_then_else(
                                    root == length // 4,
                                    -right_r,
                                    right_r * wi + right_i * wr,
                                ),
                            ),
                        )
                        butterfly[low, 0] = left_r + prod_r
                        butterfly[low, 1] = left_i + prod_i
                        butterfly[high, 0] = left_r - prod_r
                        butterfly[high, 1] = left_i - prod_i

                for index in T.unroll(radix):
                    if last:
                        frequency = index * (length // radix) + lane
                        output[row, frequency, 0] = butterfly[index, 0]
                        output[row, frequency, 1] = butterfly[index, 1]
                    else:
                        offset = start + index * stride
                        root = residue * index * (length // (radix * stride))
                        wr, wi = twiddle[root, 0], twiddle[root, 1]
                        real, imag = butterfly[index, 0], butterfly[index, 1]
                        values[offset, 0] = T.if_then_else(index == 0, real, real * wr - imag * wi)
                        values[offset, 1] = T.if_then_else(index == 0, imag, real * wi + imag * wr)

        def emit_stages(values, source, twiddle, output, row):
            for step in range(stages):
                stride = 1 << ((stages - 1 - step) * radix_bits)
                stage(values, source, twiddle, output, row, stride, step == 0, step == stages - 1)

        @T.prim_func
        def main(
            source: T.Tensor((batch, length, 2), "float64"),
            twiddle: T.Tensor((length, 2), "float64"),
            output: T.Tensor((batch, length, 2), "float64"),
        ):
            with T.Kernel(batch, threads=threads) as row:
                values = T.alloc_shared((length, 2), "float64")
                emit_stages(values, source, twiddle, output, row)

        return main

    return build()
