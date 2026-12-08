"""Standalone dense NeoX programs; position-based dispatch lives in query_neox/longrope."""

import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def _paired_neox(batch, seq_len, num_heads, head_dim, dtype):
    half = head_dim // 2
    heads = batch * seq_len * num_heads
    elements = heads * head_dim

    @tilelang.jit(out_idx=[3])
    def build(threads, width):
        vectors_per_half = half // width
        vectors = heads * vectors_per_half

        @T.prim_func
        def main(
            x: T.Tensor((elements,), dtype),
            cos: T.Tensor((seq_len, half), dtype),
            sin: T.Tensor((seq_len, half), dtype),
            y: T.Tensor((elements,), dtype),
        ):
            with T.Kernel(T.ceildiv(vectors, threads), threads=threads) as block:
                vector = block * threads + T.get_thread_binding()
                low = T.alloc_local((width,), dtype)
                high = T.alloc_local((width,), dtype)
                cos_local = T.alloc_local((width,), dtype)
                sin_local = T.alloc_local((width,), dtype)
                if vector < vectors:
                    head = vector // vectors_per_half
                    token = head // num_heads % seq_len
                    col = vector % vectors_per_half * width
                    base = head * head_dim + col
                    for item in T.vectorized(width):
                        low[item] = x[base + item]
                        high[item] = x[base + half + item]
                        cos_local[item] = cos[token, col + item]
                        sin_local[item] = sin[token, col + item]
                    for item in T.unroll(width):
                        lo = T.cast(low[item], "float32")
                        hi = T.cast(high[item], "float32")
                        c = T.cast(cos_local[item], "float32")
                        s = T.cast(sin_local[item], "float32")
                        low[item] = T.cast(lo * c - hi * s, dtype)
                        high[item] = T.cast(hi * c + lo * s, dtype)
                    for item in T.vectorized(width):
                        y[base + item] = low[item]
                        y[base + half + item] = high[item]

        return main

    return build


@functools.lru_cache(maxsize=32)
def _reuse_neox(batch, seq_len, num_heads, head_dim):
    half = head_dim // 2
    elements = batch * seq_len * num_heads * head_dim

    @tilelang.jit(out_idx=[3])
    def build(threads, width):
        col_lanes = half // width
        head_lanes = threads // col_lanes
        head_tiles = num_heads // (2 * head_lanes)

        @T.prim_func
        def main(
            x: T.Tensor((elements,), "float16"),
            cos: T.Tensor((seq_len, half), "float16"),
            sin: T.Tensor((seq_len, half), "float16"),
            y: T.Tensor((elements,), "float16"),
        ):
            with T.Kernel(batch * seq_len * head_tiles, threads=threads) as block:
                row = block // head_tiles
                lane = T.get_thread_binding()
                col = lane % col_lanes * width
                cs = T.alloc_local((width,), "float32")
                sn = T.alloc_local((width,), "float32")
                for item in T.vectorized(width):
                    cs[item] = T.cast(cos[row % seq_len, col + item], "float32")
                    sn[item] = T.cast(sin[row % seq_len, col + item], "float32")
                for group in T.unroll(2):
                    head = (block % head_tiles * 2 + group) * head_lanes + lane // col_lanes
                    base = (row * num_heads + head) * head_dim + col
                    lo = T.alloc_local((width,), "float32")
                    hi = T.alloc_local((width,), "float32")
                    out_lo = T.alloc_local((width,), "float16")
                    out_hi = T.alloc_local((width,), "float16")
                    for item in T.vectorized(width):
                        lo[item] = T.cast(x[base + item], "float32")
                        hi[item] = T.cast(x[base + half + item], "float32")
                    for item in T.unroll(width):
                        out_lo[item] = T.cast(lo[item] * cs[item] - hi[item] * sn[item], "float16")
                        out_hi[item] = T.cast(hi[item] * cs[item] + lo[item] * sn[item], "float16")
                    for item in T.vectorized(width):
                        y[base + item] = out_lo[item]
                        y[base + half + item] = out_hi[item]

        return main

    return build
