import functools

import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-2, -1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def vector_decode(batch, heads, dim, scale, dtype, warps, value_lanes, width, l2norm=False):
    warp_size = 32
    key_lanes = warp_size // value_lanes
    hops = key_lanes.bit_length() - 1
    steps = dim // key_lanes
    warp_columns = value_lanes * width
    cta_columns = warp_columns * warps
    token_shape = (batch, 1, heads, dim)
    state_shape = (batch, heads, dim, dim)

    @T.prim_func
    def main(
        query: T.Tensor(token_shape, dtype),
        key: T.Tensor(token_shape, dtype),
        value: T.Tensor(token_shape, dtype),
        beta: T.Tensor((batch, 1, heads), dtype),
        state: T.Tensor(state_shape, "float32"),
        output: T.Tensor(token_shape, dtype),
        final_state: T.Tensor(state_shape, "float32"),
    ):
        with T.Kernel(dim // cta_columns, heads, batch, threads=warps * warp_size) as (
            tile,
            head,
            row,
        ):
            thread = T.get_thread_binding()
            lane = thread % warp_size
            key_lane = lane // value_lanes
            column = (
                tile * cta_columns
                + (thread // warp_size) * warp_columns
                + lane % value_lanes * width
            )
            saved = T.alloc_local((steps, width), "float32")
            keys = T.alloc_local((steps,), "float32")
            predicted = T.alloc_local((width,), "float32")
            changes = T.alloc_local((width,), "float32")
            result = T.alloc_local((width,), "float32")
            coeff = T.cast(beta[row, 0, head], "float32")
            query_scale = T.alloc_var("float32", scale)
            key_scale = T.alloc_var("float32", 1.0)
            if l2norm:
                query_square = T.alloc_var("float32", 0.0)
                key_square = T.alloc_var("float32", 0.0)
                for step in T.unroll(steps):
                    position = step * key_lanes + key_lane
                    raw_query = T.cast(query[row, 0, head, position], "float32")
                    keys[step] = T.cast(key[row, 0, head, position], "float32")
                    query_square += raw_query * raw_query
                    key_square += keys[step] * keys[step]
                for hop in T.unroll(hops):
                    query_square += T.shfl_xor(query_square, 16 >> hop)
                    key_square += T.shfl_xor(key_square, 16 >> hop)
                query_scale *= T.rsqrt(query_square + 1e-6)
                key_scale = T.rsqrt(key_square + 1e-6)
            for component in T.unroll(width):
                predicted[component] = 0.0
                result[component] = 0.0
            for step in T.unroll(steps):
                position = step * key_lanes + key_lane
                if l2norm:
                    keys[step] *= key_scale
                else:
                    keys[step] = T.cast(key[row, 0, head, position], "float32")
                for component in T.vectorized(width):
                    saved[step, component] = state[row, head, position, column + component]
                for component in T.unroll(width):
                    predicted[component] += saved[step, component] * keys[step]
            for component in T.unroll(width):
                for hop in T.unroll(hops):
                    predicted[component] += T.shfl_xor(predicted[component], 16 >> hop)
                changes[component] = coeff * (
                    T.cast(value[row, 0, head, column + component], "float32")
                    - predicted[component]
                )
            for step in T.unroll(steps):
                position = step * key_lanes + key_lane
                scaled_query = T.cast(query[row, 0, head, position], "float32") * query_scale
                for component in T.unroll(width):
                    saved[step, component] += keys[step] * changes[component]
                    result[component] += scaled_query * saved[step, component]
                for component in T.vectorized(width):
                    final_state[row, head, position, column + component] = saved[step, component]
            for component in T.unroll(width):
                for hop in T.unroll(hops):
                    result[component] += T.shfl_xor(result[component], 16 >> hop)
            if key_lane == 0:
                for component in T.vectorized(width):
                    output[row, 0, head, column + component] = T.cast(result[component], dtype)

    return main


@functools.lru_cache(maxsize=64)
def coalesced_decode(batch, heads, dim, scale, dtype, l2norm, has_initial_state):
    value_tile = 32
    key_groups = 4
    key_chunk = dim // key_groups
    state_shape = (batch, heads, dim, dim) if has_initial_state else (1,)

    @tilelang.jit(out_idx=[-2, -1], compile_flags=["-O3", "-DENABLE_BF16", "--use_fast_math"])
    def build():
        @T.prim_func
        def main(
            query: T.Tensor((batch, 1, heads, dim), dtype),
            key: T.Tensor((batch, 1, heads, dim), dtype),
            value: T.Tensor((batch, 1, heads, dim), dtype),
            gate: T.Tensor((1,), dtype),
            beta: T.Tensor((batch, 1, heads), dtype),
            log_decay: T.Tensor((1,), "float32"),
            bias: T.Tensor((1,), "float32"),
            state: T.Tensor(state_shape, "float32"),
            output: T.Tensor((batch, 1, heads, dim), dtype),
            final_state: T.Tensor((batch, heads, dim, dim), "float32"),
        ):
            with T.Kernel(T.ceildiv(dim, value_tile), heads, batch, threads=128) as (
                tile,
                head,
                sequence,
            ):
                thread = T.get_thread_binding()
                key_group = thread // value_tile
                column = tile * value_tile + thread % value_tile
                query_shared = T.alloc_shared((dim,), "float32")
                key_shared = T.alloc_shared((dim,), "float32")
                partials = T.alloc_shared((key_groups, value_tile), "float32")
                delta = T.alloc_shared((value_tile,), "float32")
                saved = T.alloc_local((key_chunk,), "float32")
                predicted = T.alloc_local((1,), "float32")
                updated_dot = T.alloc_local((1,), "float32")
                query_square = T.alloc_local((1,), "float32")
                key_square = T.alloc_local((1,), "float32")
                reduced = T.alloc_local((1,), "float32")
                if thread < dim:
                    query_shared[thread] = query[sequence, 0, head, thread].astype("float32")
                    key_shared[thread] = key[sequence, 0, head, thread].astype("float32")
                T.sync_threads()
                if thread == 0:
                    if l2norm:
                        query_square[0] = 0
                        key_square[0] = 0
                        for position in T.serial(dim):
                            query_square[0] += query_shared[position] * query_shared[position]
                            key_square[0] += key_shared[position] * key_shared[position]
                        for position in T.serial(dim):
                            query_shared[position] *= T.rsqrt(query_square[0] + 1e-6) * scale
                            key_shared[position] *= T.rsqrt(key_square[0] + 1e-6)
                    else:
                        for position in T.serial(dim):
                            query_shared[position] *= scale
                T.sync_threads()
                predicted[0] = 0
                for offset in T.unroll(key_chunk):
                    position = key_group * key_chunk + offset
                    if has_initial_state:
                        saved[offset] = state[sequence, head, position, column]
                    else:
                        saved[offset] = 0
                    predicted[0] += saved[offset] * key_shared[position]
                partials[key_group, thread % value_tile] = predicted[0]
                T.sync_threads()
                if key_group == 0:
                    reduced[0] = 0
                    for group in T.unroll(key_groups):
                        reduced[0] += partials[group, thread % value_tile]
                    delta[thread % value_tile] = beta[sequence, 0, head].astype("float32") * (
                        value[sequence, 0, head, column].astype("float32") - reduced[0]
                    )
                T.sync_threads()
                updated_dot[0] = 0
                for offset in T.unroll(key_chunk):
                    position = key_group * key_chunk + offset
                    saved[offset] += key_shared[position] * delta[thread % value_tile]
                    final_state[sequence, head, position, column] = saved[offset]
                    updated_dot[0] += saved[offset] * query_shared[position]
                partials[key_group, thread % value_tile] = updated_dot[0]
                T.sync_threads()
                if key_group == 0:
                    reduced[0] = 0
                    for group in T.unroll(key_groups):
                        reduced[0] += partials[group, thread % value_tile]
                    output[sequence, 0, head, column] = reduced[0].astype(dtype)

        return main

    return build
