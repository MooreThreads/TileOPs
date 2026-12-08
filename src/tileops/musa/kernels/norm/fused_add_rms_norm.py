import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES

DECODE_WIDTHS = (4096, 8192)


@functools.lru_cache(maxsize=32)
def fused_add_rms_norm_decode_kernel(columns, eps):
    @tilelang.jit(out_idx=[3, 4])
    def build(threads):
        width = 8
        waves = columns // (threads * width)
        warps = threads // WARP_LANES
        dtype = "bfloat16"

        @T.prim_func
        def main(
            x: T.Tensor[(1, columns), dtype],
            residual: T.Tensor[(1, columns), dtype],
            weight: T.Tensor[(columns,), dtype],
            output: T.Tensor[(1, columns), dtype],
            residual_out: T.Tensor[(1, columns), dtype],
        ):
            with T.Kernel(1, threads=threads):
                thread = T.get_thread_binding()
                loaded = T.alloc_local((width,), dtype)
                summed = T.alloc_local((waves * width,), dtype)
                partial = T.alloc_local((waves,), "float32")
                warp_sums = T.alloc_shared((warps,), "float32")

                for wave in T.unroll(waves):
                    partial[wave] = 0.0
                    base = (wave * threads + thread) * width
                    for vec in T.vectorized(width):
                        loaded[vec] = x[0, base + vec]
                    for vec in T.vectorized(width):
                        summed[wave * width + vec] = residual[0, base + vec]
                    for vec in T.unroll(width):
                        summed[wave * width + vec] += loaded[vec]
                        value = T.cast(summed[wave * width + vec], "float32")
                        partial[wave] += value * value
                for wave in T.unroll(1, waves):
                    partial[0] += partial[wave]
                for step in T.unroll(WARP_LANES.bit_length() - 1):
                    partial[0] += T.shfl_xor(partial[0], WARP_LANES >> (step + 1))
                if thread % WARP_LANES == 0:
                    warp_sums[thread // WARP_LANES] = partial[0]
                T.sync_threads()
                partial[0] = warp_sums[thread % warps]
                for step in T.unroll(warps.bit_length() - 1):
                    partial[0] += T.shfl_xor(partial[0], warps >> (step + 1))
                inv_rms = T.rsqrt(partial[0] * (1.0 / columns) + eps)

                for wave in T.unroll(waves):
                    base = (wave * threads + thread) * width
                    for vec in T.vectorized(width):
                        loaded[vec] = weight[base + vec]
                    for vec in T.unroll(width):
                        value = T.cast(summed[wave * width + vec], "float32")
                        loaded[vec] = T.cast(
                            value * inv_rms * T.cast(loaded[vec], "float32"), dtype
                        )
                    for vec in T.vectorized(width):
                        output[0, base + vec] = loaded[vec]
                    for vec in T.vectorized(width):
                        residual_out[0, base + vec] = summed[wave * width + vec]

        return main

    return build
