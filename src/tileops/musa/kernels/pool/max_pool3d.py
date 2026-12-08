import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
@tilelang.jit(out_idx=[1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def packed_max_pool3d(planes: int, depth: int, height: int, width: int, dtype: str):
    """One 64-bit input load per source row for each pair of 2×2 windows."""
    threads = 256
    out_h, out_w = height // 2, width // 2
    rows, pairs_per_row = planes * depth * out_h, out_w // 2
    count = rows * pairs_per_row

    @T.prim_func
    def main(
        x: T.Tensor((planes, depth, height, width), dtype),
        y: T.Tensor((planes, depth, out_h, out_w), dtype),
    ):
        source = T.Tensor((rows, 2, width), dtype, x.data)
        output = T.Tensor((rows, out_w), dtype, y.data)
        with T.Kernel(T.ceildiv(count, threads), threads=threads) as block:
            index = block * threads + T.get_thread_binding()
            if count % threads == 0 or index < count:
                row, col = index // pairs_per_row, index % pairs_per_row * 2
                values = T.alloc_local((4,), dtype)
                best = T.alloc_local((2,), "float32")
                for slot in T.unroll(2):
                    best[slot] = -T.infinity("float32")
                for tap_h in T.unroll(2):
                    for item in T.vectorized(4):
                        values[item] = source[row, tap_h, col * 2 + item]
                    for slot in T.unroll(2):
                        for tap_w in T.unroll(2):
                            value = T.cast(values[slot * 2 + tap_w], "float32")
                            peak = best[slot]
                            best[slot] = T.if_then_else(T.isnan(value) or value > peak, value, peak)
                for slot in T.vectorized(2):
                    output[row, col + slot] = T.cast(best[slot], dtype)

    return main


@functools.lru_cache(maxsize=32)
@tilelang.jit(out_idx=[1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def packed_max_pool3d_depth_pairs(planes: int, depth: int, height: int, width: int, dtype: str):
    """Pool two adjacent 2×2×2 windows per thread with four 64-bit loads."""
    threads = 256
    out_d, out_h, out_w = depth // 2, height // 2, width // 2
    pairs_per_row = out_w // 2
    rows = planes * out_d * out_h
    count = rows * pairs_per_row

    @T.prim_func
    def pool_pairs(
        x: T.Tensor((planes, depth, height, width), dtype),
        y: T.Tensor((planes, out_d, out_h, out_w), dtype),
    ):
        source = T.Tensor((planes * out_d, 2, out_h, 2, width), dtype, x.data)
        output = T.Tensor((rows, out_w), dtype, y.data)
        with T.Kernel(T.ceildiv(count, threads), threads=threads) as block:
            index = block * threads + T.get_thread_binding()
            if count % threads == 0 or index < count:
                row, col = index // pairs_per_row, index % pairs_per_row * 2
                depth_row, height_row = row // out_h, row % out_h
                values = T.alloc_local((4,), dtype)
                best = T.alloc_local((2,), "float32")
                for slot in T.unroll(2):
                    best[slot] = -T.infinity("float32")
                for tap_d in T.unroll(2):
                    for tap_h in T.unroll(2):
                        for item in T.vectorized(4):
                            values[item] = source[
                                depth_row, tap_d, height_row, tap_h, col * 2 + item
                            ]
                        for slot in T.unroll(2):
                            for tap_w in T.unroll(2):
                                value = T.cast(values[slot * 2 + tap_w], "float32")
                                peak = best[slot]
                                best[slot] = T.if_then_else(
                                    T.isnan(value) or value > peak, value, peak
                                )
                for slot in T.vectorized(2):
                    output[row, col + slot] = T.cast(best[slot], dtype)

    return pool_pairs
