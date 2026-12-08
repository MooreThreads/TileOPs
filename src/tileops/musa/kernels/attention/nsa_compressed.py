"""MUSA compressed NSA with explicitly masked empty rows."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=32)
def _compressed_mma(batch, tokens, heads, kv_heads, dim, dim_v, chunks, block_size, scale, dtype):
    groups = heads // kv_heads
    heads_per_token = min(32, max(16, tilelang.math.next_power_of_2(groups)))
    tile_m, tile_n = 64, 32
    tokens_per_cta = tile_m // heads_per_token
    width_k = max(64, tilelang.math.next_power_of_2(dim))
    width_v = max(64, tilelang.math.next_power_of_2(dim_v))
    scale2 = scale * LOG2E

    @tilelang.jit(
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((tokens, heads, dim), dtype),
            k: T.Tensor((chunks, kv_heads, dim), dtype),
            v: T.Tensor((chunks, kv_heads, dim_v), dtype),
            offsets: T.Tensor((batch + 1,), "int32"),
            chunk_offsets: T.Tensor((batch + 1,), "int32"),
            mapping: T.Tensor((tokens, 2), "int32"),
            output: T.Tensor((tokens, heads, dim_v), dtype),
            lse: T.Tensor((heads, tokens), "float32"),
        ):
            with T.Kernel(
                T.ceildiv(tokens, tokens_per_cta),
                kv_heads,
                T.ceildiv(groups, heads_per_token),
                threads=128,
            ) as (block, kv_head, group_tile):
                query = T.alloc_shared((tile_m, width_k), dtype)
                key = T.alloc_shared((tile_n, width_k), dtype)
                value = T.alloc_shared((tile_n, width_v), dtype)
                prob = T.alloc_shared((tile_m, tile_n), dtype)
                start = T.alloc_shared((tokens_per_cta,), "int32")
                end = T.alloc_shared((tokens_per_cta,), "int32")
                scores = T.alloc_fragment((tile_m, tile_n), "float32")
                acc = T.alloc_fragment((tile_m, width_v), "float32")
                peak = T.alloc_fragment((tile_m,), "float32")
                panel_peak = T.alloc_fragment((tile_m,), "float32")
                total = T.alloc_fragment((tile_m,), "float32")
                panel_total = T.alloc_fragment((tile_m,), "float32")
                rescale = T.alloc_shared((tile_m,), "float32")
                norm = T.alloc_shared((tile_m,), "float32")

                first = block * tokens_per_cta
                last = T.min(first + tokens_per_cta - 1, tokens - 1)
                first_chunk = chunk_offsets[mapping[first, 0]]
                last_request = mapping[last, 0]
                last_chunk = T.min(
                    chunk_offsets[last_request] + (mapping[last, 1] + 1) // block_size,
                    chunk_offsets[last_request + 1],
                )
                for local in T.Parallel(tokens_per_cta):
                    if first + local < tokens:
                        request = mapping[first + local, 0]
                        start[local] = chunk_offsets[request]
                        end[local] = T.min(
                            start[local] + (mapping[first + local, 1] + 1) // block_size,
                            chunk_offsets[request + 1],
                        )
                    else:
                        start[local] = 0
                        end[local] = 0
                for row, col in T.Parallel(tile_m, width_k):
                    token = first + row // heads_per_token
                    head = group_tile * heads_per_token + row % heads_per_token
                    query[row, col] = T.if_then_else(
                        (token < tokens) & (head < groups) & (col < dim),
                        q[token, kv_head * groups + head, col],
                        0,
                    )
                T.clear(acc)
                T.clear(total)
                T.fill(peak, -1e30)
                for panel in T.serial(T.ceildiv(last_chunk - first_chunk, tile_n)):
                    base = first_chunk + panel * tile_n
                    for row, col in T.Parallel(tile_n, width_k):
                        key[row, col] = T.if_then_else(
                            (base + row < last_chunk) & (col < dim), k[base + row, kv_head, col], 0
                        )
                    for row, col in T.Parallel(tile_n, width_v):
                        value[row, col] = T.if_then_else(
                            (base + row < last_chunk) & (col < dim_v),
                            v[base + row, kv_head, col],
                            0,
                        )
                    T.gemm(query, key, scores, transpose_B=True, clear_accum=True)
                    for row, col in T.Parallel(tile_m, tile_n):
                        local = row // heads_per_token
                        visible = (base + col >= start[local]) & (base + col < end[local])
                        scores[row, col] = T.if_then_else(visible, scores[row, col] * scale2, -1e30)
                    T.reduce_max(scores, panel_peak, dim=1)
                    for row in T.Parallel(tile_m):
                        updated = T.max(peak[row], panel_peak[row])
                        factor = T.exp2(peak[row] - updated)
                        peak[row] = updated
                        total[row] *= factor
                        rescale[row] = factor
                    for row, col in T.Parallel(tile_m, tile_n):
                        score = scores[row, col]
                        scores[row, col] = T.if_then_else(
                            score == -1e30, 0, T.exp2(score - peak[row])
                        )
                        prob[row, col] = T.cast(scores[row, col], dtype)
                    T.reduce_sum(scores, panel_total, dim=1)
                    for row in T.Parallel(tile_m):
                        total[row] += panel_total[row]
                    for row, col in T.Parallel(tile_m, width_v):
                        acc[row, col] *= rescale[row]
                    T.gemm(prob, value, acc)
                for row in T.Parallel(tile_m):
                    token = first + row // heads_per_token
                    head = group_tile * heads_per_token + row % heads_per_token
                    mass = total[row]
                    norm[row] = T.max(mass, 1)
                    if (token < tokens) & (head < groups):
                        lse[kv_head * groups + head, token] = T.if_then_else(
                            mass > 0, (peak[row] + T.log2(mass)) / LOG2E, -T.infinity("float32")
                        )
                for row, col in T.Parallel(tile_m, width_v):
                    token = first + row // heads_per_token
                    head = group_tile * heads_per_token + row % heads_per_token
                    if (token < tokens) & (head < groups) & (col < dim_v):
                        output[token, kv_head * groups + head, col] = T.cast(
                            acc[row, col] / norm[row], dtype
                        )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _compressed(batch, tokens, heads, kv_heads, dim, dim_v, chunks, block_size, scale, dtype):
    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((tokens, heads, dim), dtype),
            k: T.Tensor((chunks, kv_heads, dim), dtype),
            v: T.Tensor((chunks, kv_heads, dim_v), dtype),
            offsets: T.Tensor((batch + 1,), "int32"),
            chunk_offsets: T.Tensor((batch + 1,), "int32"),
            mapping: T.Tensor((tokens, 2), "int32"),
            output: T.Tensor((tokens, heads, dim_v), dtype),
            lse: T.Tensor((heads, tokens), "float32"),
        ):
            with T.Kernel(tokens, heads, T.ceildiv(dim_v, 128), threads=128) as (token, head, tile):
                request = mapping[token, 0]
                position = mapping[token, 1]
                count = T.alloc_var("int32", (position + 1) // block_size)
                available = chunk_offsets[request + 1] - chunk_offsets[request]
                if count > available:
                    count = available
                for lane in T.Parallel(128):
                    channel = tile * 128 + lane
                    if channel < dim_v:
                        maximum = T.alloc_var("float32", 0)
                        total = T.alloc_var("float32", 0)
                        result = T.alloc_var("float32", 0)
                        for chunk in T.serial(count):
                            dot = T.alloc_var("float32", 0)
                            for reduction in T.serial(dim):
                                dot += T.cast(q[token, head, reduction], "float32") * T.cast(
                                    k[
                                        chunk_offsets[request] + chunk,
                                        head // (heads // kv_heads),
                                        reduction,
                                    ],
                                    "float32",
                                )
                            score = dot * T.float32(scale)
                            maximum = T.max(maximum, score)
                        for chunk in T.serial(count):
                            dot = T.alloc_var("float32", 0)
                            for reduction in T.serial(dim):
                                dot += T.cast(q[token, head, reduction], "float32") * T.cast(
                                    k[
                                        chunk_offsets[request] + chunk,
                                        head // (heads // kv_heads),
                                        reduction,
                                    ],
                                    "float32",
                                )
                            weight = T.exp(dot * T.float32(scale) - maximum)
                            result += weight * T.cast(
                                v[
                                    chunk_offsets[request] + chunk,
                                    head // (heads // kv_heads),
                                    channel,
                                ],
                                "float32",
                            )
                            total += weight
                        if total > 0:
                            output[token, head, channel] = T.cast(result / total, dtype)
                        else:
                            output[token, head, channel] = T.cast(0, dtype)
                        if channel == 0:
                            if total > 0:
                                lse[head, token] = maximum + T.log(total)
                            else:
                                lse[head, token] = -T.infinity("float32")

        return main

    return build()
