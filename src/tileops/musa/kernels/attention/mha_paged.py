import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E

KEY_TILE = 64
CHANNEL_LANES = 16
THREADS = 128


@functools.lru_cache(maxsize=64)
def mha_paged_simt(
    batch, heads, rows, dim, pool_rows, page_size, pages, key_tile, splits, dtype, scale, causal
):
    query_heads = rows * heads
    vector = dim // CHANNEL_LANES
    token_lanes = THREADS // CHANNEL_LANES
    scale2 = scale * LOG2E
    product_layout = T.Fragment(
        (key_tile, dim),
        forward_thread_fn=lambda token, channel: (
            (token % token_lanes) * CHANNEL_LANES + channel // vector
        ),
        forward_index_fn=lambda token, channel: token // token_lanes * vector + channel % vector,
    )

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_fast_math": True})
    def build_partial():
        @T.prim_func
        def main(
            query: T.Tensor((batch, rows, heads, dim), dtype),
            keys: T.Tensor((pool_rows, heads, dim), dtype),
            values: T.Tensor((pool_rows, heads, dim), dtype),
            lengths: T.Tensor((batch,), "int32"),
            table: T.Tensor((batch, pages), "int32"),
            partial: T.Tensor((batch, query_heads, splits, dim), "float32"),
            stats: T.Tensor((batch, query_heads, splits, 2), "float32"),
        ):
            with T.Kernel(query_heads, splits, batch, threads=THREADS) as (work, split, request):
                row = work // heads
                head = work % heads
                q_shared = T.alloc_shared((dim,), dtype)
                products = T.alloc_fragment((key_tile, dim), "float32")
                scores = T.alloc_fragment((key_tile,), "float32")
                peak = T.alloc_fragment((1,), "float32")
                weight_sum = T.alloc_fragment((1,), "float32")
                numerator = T.alloc_fragment((dim,), "float32")
                T.annotate_layout({products: product_layout})

                start = split * key_tile
                length = lengths[request]
                visible = T.max(0, length - rows + row + 1) if causal else length
                base = T.if_then_else(
                    start < visible,
                    table[request, start // page_size] * page_size + start % page_size,
                    0,
                )
                T.copy(query[request, row, head, :], q_shared, disable_tma=True)
                for token, channel in T.Parallel(key_tile, dim):
                    key = T.if_then_else(
                        start + token < visible, keys[base + token, head, channel], 0
                    )
                    products[token, channel] = T.cast(q_shared[channel], "float32") * T.cast(
                        key, "float32"
                    )
                T.reduce_sum(products, scores, dim=1)
                for token in T.Parallel(key_tile):
                    scores[token] = T.if_then_else(
                        start + token < visible, scores[token] * scale2, -1.0e30
                    )
                T.reduce_max(scores, peak, dim=0)
                for token in T.Parallel(key_tile):
                    scores[token] = T.if_then_else(
                        start + token < visible, T.exp2(scores[token] - peak[0]), 0
                    )
                T.reduce_sum(scores, weight_sum, dim=0)
                for token, channel in T.Parallel(key_tile, dim):
                    value = T.if_then_else(
                        start + token < visible, values[base + token, head, channel], 0
                    )
                    products[token, channel] = scores[token] * T.cast(value, "float32")
                T.reduce_sum(products, numerator, dim=0)
                for channel in T.Parallel(dim):
                    partial[request, work, split, channel] = numerator[channel]
                T.copy(peak[0], stats[request, work, split, 0])
                T.copy(weight_sum[0], stats[request, work, split, 1])

        return main

    @tilelang.jit(out_idx=[-1], target="musa", pass_configs={"tl.enable_fast_math": True})
    def build_merge():
        @T.prim_func
        def main(
            partial: T.Tensor((batch, query_heads, splits, dim), "float32"),
            stats: T.Tensor((batch, query_heads, splits, 2), "float32"),
            result: T.Tensor((batch, rows, heads, dim), dtype),
        ):
            with T.Kernel(query_heads, batch, threads=THREADS) as (work, request):
                peaks = T.alloc_fragment((splits,), "float32")
                max_peak = T.alloc_fragment((1,), "float32")
                gains = T.alloc_fragment((splits,), "float32")
                weights = T.alloc_fragment((splits,), "float32")
                weight_sum = T.alloc_fragment((1,), "float32")
                numerator = T.alloc_fragment((dim,), "float32")
                for split in T.Parallel(splits):
                    peaks[split] = stats[request, work, split, 0]
                T.reduce_max(peaks, max_peak, dim=0)
                for split in T.Parallel(splits):
                    gains[split] = T.exp2(peaks[split] - max_peak[0])
                    weights[split] = gains[split] * stats[request, work, split, 1]
                T.reduce_sum(weights, weight_sum, dim=0)
                if splits * dim <= 64 * THREADS:
                    terms = T.alloc_fragment((splits, dim), "float32")
                    for split, channel in T.Parallel(splits, dim):
                        terms[split, channel] = (
                            gains[split] * partial[request, work, split, channel]
                        )
                    T.reduce_sum(terms, numerator, dim=0)
                else:
                    shared_gains = T.alloc_shared((splits,), "float32")
                    T.copy(gains, shared_gains)
                    T.clear(numerator)
                    for split in T.serial(splits):
                        for channel in T.Parallel(dim):
                            numerator[channel] += (
                                shared_gains[split] * partial[request, work, split, channel]
                            )
                for channel in T.Parallel(dim):
                    result[request, work // heads, work % heads, channel] = numerator[
                        channel
                    ] / T.max(weight_sum[0], 1.0)

        return main

    return build_partial(), build_merge()
