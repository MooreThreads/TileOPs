"""MUSA register packing for an exact power-of-two CTA of 16-byte input vectors."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES

ELEMENTS_PER_LANE = VECTOR_ACCESS_BYTES // 2
MAX_THREADS = 512


def register_pack_threads(group_size: int) -> int:
    threads, remainder = divmod(group_size, ELEMENTS_PER_LANE)
    if not remainder and WARP_LANES < threads <= MAX_THREADS and not (threads & (threads - 1)):
        return threads
    return 0


@functools.lru_cache(maxsize=32)
def int4_quant_register_pack(rows: int, cols: int, group_size: int, threads: int):
    total = rows * cols
    groups = total // group_size
    warps = threads // WARP_LANES

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            values: T.Tensor((total,), "float16"),
            packed: T.Tensor((total // ELEMENTS_PER_LANE,), "uint32"),
            params: T.Tensor((groups, 2), "float32"),
        ):
            with T.Kernel(groups, threads=threads) as group:
                lane = T.get_thread_binding()
                chunk = group * threads + lane
                local = T.alloc_local((ELEMENTS_PER_LANE,), "float16")
                warp_lows = T.alloc_shared((warps,), "float32")
                warp_highs = T.alloc_shared((warps,), "float32")
                low = T.alloc_var("float32", T.float32(65504))
                high = T.alloc_var("float32", T.float32(-65504))
                for item in T.vectorized(ELEMENTS_PER_LANE):
                    local[item] = values[chunk * ELEMENTS_PER_LANE + item]
                for item in T.unroll(ELEMENTS_PER_LANE):
                    wide = T.cast(local[item], "float32")
                    low = T.min(low, wide)
                    high = T.max(high, wide)
                for step in T.unroll(WARP_LANES.bit_length() - 1):
                    distance = T.int32(WARP_LANES // 2) >> step
                    low = T.min(low, T.shfl_xor(low, distance, width=WARP_LANES))
                    high = T.max(high, T.shfl_xor(high, distance, width=WARP_LANES))
                if lane % WARP_LANES == 0:
                    warp_lows[lane // WARP_LANES] = low
                    warp_highs[lane // WARP_LANES] = high
                T.sync_threads()
                low = warp_lows[lane % warps]
                high = warp_highs[lane % warps]
                for step in T.unroll(warps.bit_length() - 1):
                    distance = T.int32(warps // 2) >> step
                    low = T.min(low, T.shfl_xor(low, distance, width=WARP_LANES))
                    high = T.max(high, T.shfl_xor(high, distance, width=WARP_LANES))
                multiplier = T.if_then_else(
                    high == low, T.float32(1), T.ieee_fdiv(T.float32(16), high - low)
                )
                offset = (high + low) * 0.5
                if lane == 0:
                    params[group, 0] = T.ieee_fdiv(T.float32(1), multiplier)
                    params[group, 1] = offset
                word = T.alloc_var("uint32", T.uint32(0))
                for item in T.unroll(ELEMENTS_PER_LANE):
                    wide = T.cast(local[item], "float32")
                    code = T.cast(
                        T.clamp(T.nearbyint((wide - offset) * multiplier), -8.0, 7.0), "int32"
                    )
                    word = word | (T.cast(code & 15, "uint32") << ((item ^ 1) * 4))
                packed[chunk] = word

        return main

    return build()
