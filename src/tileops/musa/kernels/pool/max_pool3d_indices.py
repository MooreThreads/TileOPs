import functools

import tilelang
from tilelang.musa import language as T


@functools.lru_cache(maxsize=32)
@tilelang.jit(out_idx=[1, 2], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def packed_max_pool3d_indices(planes: int, depth: int, height: int, width: int, dtype: str):
    """Load and store pairs of non-overlapping 2×2 windows without shared memory."""
    persist = dtype == "float32"
    threads = 256 if persist else 128
    out_h, out_w = height // 2, width // 2
    volume_rows = depth * out_h
    rows, pairs_per_row = planes * volume_rows, out_w // 2
    count = rows * pairs_per_row
    index_dtype = "int32" if depth * height * width <= 2**31 else "int64"

    @T.prim_func
    def main(
        x: T.Tensor((planes, depth, height, width), dtype),
        y: T.Tensor((planes, depth, out_h, out_w), dtype),
        indices: T.Tensor((planes, depth, out_h, out_w), "int64"),
    ):
        source = T.Tensor((rows, 2, width), dtype, x.data)
        output = T.Tensor((rows, out_w), dtype, y.data)
        position_words = T.view(indices, (rows, out_w * 2), "int32")
        with T.Kernel(T.ceildiv(count, threads), threads=threads) as block:
            pair = block * threads + T.get_thread_binding()
            if count % threads == 0 or pair < count:
                row, col = pair // pairs_per_row, pair % pairs_per_row * 2
                base = T.cast(row % volume_rows, index_dtype) * (2 * width) + col * 2
                taps = T.alloc_local((4,), dtype)
                best = T.alloc_local((2,), "float32")
                offset = T.alloc_local((2,), index_dtype)
                words = T.alloc_local((4,), "int32")
                for tap_h in T.unroll(2):
                    if persist:
                        T.copy(
                            source[row, tap_h, col * 2 : col * 2 + 4],
                            taps,
                            inner_cache_policy="cache_persist",
                            outer_cache_policy="cache_persist",
                            chrnt="l1",
                        )
                    else:
                        for tap in T.vectorized(4):
                            taps[tap] = source[row, tap_h, col * 2 + tap]
                    for slot in T.unroll(2):
                        for tap_w in T.unroll(2):
                            value = T.cast(taps[slot * 2 + tap_w], "float32")
                            if tap_h == 0 and tap_w == 0:
                                best[slot] = value
                                offset[slot] = 0
                            else:
                                take = T.isnan(value) or value > best[slot]
                                best[slot] = T.if_then_else(take, value, best[slot])
                                offset[slot] = T.if_then_else(
                                    take, tap_h * width + tap_w, offset[slot]
                                )
                for slot in T.vectorized(2):
                    output[row, col + slot] = T.cast(best[slot], dtype)
                for slot in T.unroll(2):
                    position = base + slot * 2 + offset[slot]
                    words[slot * 2] = T.cast(position, "int32")
                    if index_dtype == "int32":
                        words[slot * 2 + 1] = 0
                    else:
                        words[slot * 2 + 1] = T.cast(position >> 32, "int32")
                for word in T.vectorized(4):
                    position_words[row, col * 2 + word] = words[word]

    return main
