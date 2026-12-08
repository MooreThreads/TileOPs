"""Fused Add + RMSNorm with register-resident row panels across a CTA fold."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES

HELD_THREADS = 512
VECTOR = 8


@lru_cache(maxsize=32)
def fused_add_rms_norm_held(rows, columns, eps, dtype, zero_centered):
    slots = columns // VECTOR

    @tilelang.jit(out_idx=[3, 4])
    def build(threads):
        warps = threads // WARP_LANES
        panels = -(-slots // threads)

        @T.prim_func
        def held_row(
            inputs: T.Tensor((rows, columns), dtype),
            residual: T.Tensor((rows, columns), dtype),
            weight: T.Tensor((columns,), dtype),
            output: T.Tensor((rows, columns), dtype),
            residual_out: T.Tensor((rows, columns), dtype),
        ):
            with T.Kernel(rows, threads=threads) as row:
                thread = T.get_thread_binding()
                values = T.alloc_local((panels * VECTOR,), dtype)
                weights = T.alloc_local((panels * VECTOR,), dtype)
                data = T.alloc_local((VECTOR,), dtype)
                acc = T.alloc_local((1,), "float32")
                warp_sums = T.alloc_shared((warps,), "float32")
                acc[0] = 0.0
                for panel in T.unroll(panels):
                    slot = panel * threads + thread
                    if slot < slots:
                        for element in T.vectorized(VECTOR):
                            data[element] = inputs[row, slot * VECTOR + element]
                        for element in T.vectorized(VECTOR):
                            values[panel * VECTOR + element] = residual[
                                row, slot * VECTOR + element
                            ]
                        for element in T.vectorized(VECTOR):
                            weights[panel * VECTOR + element] = weight[slot * VECTOR + element]
                        for element in T.unroll(VECTOR):
                            index = panel * VECTOR + element
                            values[index] = values[index] + data[element]
                            value = T.cast(values[index], "float32")
                            acc[0] += value * value
                        for element in T.vectorized(VECTOR):
                            residual_out[row, slot * VECTOR + element] = values[
                                panel * VECTOR + element
                            ]

                for fold in T.unroll(WARP_LANES.bit_length() - 1):
                    acc[0] += T.shfl_xor(acc[0], WARP_LANES >> (fold + 1))
                if thread % WARP_LANES == 0:
                    warp_sums[thread // WARP_LANES] = acc[0]
                T.sync_threads()
                acc[0] = warp_sums[thread % warps]
                for fold in T.unroll(warps.bit_length() - 1):
                    acc[0] += T.shfl_xor(acc[0], warps >> (fold + 1))
                scale = T.rsqrt(acc[0] * (1.0 / columns) + eps)

                for panel in T.unroll(panels):
                    slot = panel * threads + thread
                    if slot < slots:
                        for element in T.unroll(VECTOR):
                            index = panel * VECTOR + element
                            multiplier = T.cast(weights[index], "float32")
                            if zero_centered:
                                multiplier += 1.0
                            data[element] = T.cast(
                                T.cast(values[index], "float32") * scale * multiplier, dtype
                            )
                        for element in T.vectorized(VECTOR):
                            output[row, slot * VECTOR + element] = data[element]

        return held_row

    return build
