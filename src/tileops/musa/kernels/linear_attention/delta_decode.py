import functools

import tilelang
import tilelang.language as T


def decode_launch_musa(batch, value_heads, dim, state_v_first, device_index):
    del device_index
    lane_group = 16
    if state_v_first:
        return {"threads": 256, "lane_group": lane_group}
    threads = 128
    columns = dim // (threads // lane_group)
    if batch * value_heads * columns >= 8 * 8192:
        threads = 256
    return {"threads": threads, "lane_group": lane_group}


@functools.lru_cache(maxsize=64)
def delta_decode_warp(batch, heads, dim_k, dim_v, dtype):
    return delta_decode_vector_warp.compile(batch, heads, dim_k, dim_v, dtype)


@tilelang.jit(out_idx=[-2, -1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def delta_decode_vector_warp(batch, heads, dim_k, dim_v, dtype="bfloat16"):
    width, value_lanes = 4, 4
    block_v = width * value_lanes
    key_lanes = 32 // value_lanes
    key_steps = dim_k // key_lanes

    @T.prim_func
    def main(
        q: T.Tensor((batch, heads, dim_k), dtype),
        k: T.Tensor((batch, heads, dim_k), dtype),
        v: T.Tensor((batch, heads, dim_v), dtype),
        beta: T.Tensor((batch, heads), dtype),
        state: T.Tensor((batch, heads, dim_k, dim_v), dtype),
        output: T.Tensor((batch, heads, dim_v), dtype),
        new_state: T.Tensor((batch, heads, dim_k, dim_v), dtype),
    ):
        with T.Kernel(dim_v // block_v, heads, batch, threads=32) as (tile, head, row):
            lane = T.get_thread_binding()
            key_lane = lane // value_lanes
            col = tile * block_v + lane % value_lanes * width
            saved = T.alloc_local((key_steps, width), "float32")
            keys = T.alloc_local((key_steps,), "float32")
            queries = T.alloc_local((key_steps,), "float32")
            predicted = T.alloc_local((width,), "float32")
            changes = T.alloc_local((width,), "float32")
            result = T.alloc_local((width,), "float32")
            for component in T.unroll(width):
                predicted[component] = 0.0
                result[component] = 0.0
            for step in T.unroll(key_steps):
                position = step * key_lanes + key_lane
                keys[step] = T.cast(k[row, head, position], "float32")
                queries[step] = T.cast(q[row, head, position], "float32")
                for component in T.vectorized(width):
                    saved[step, component] = T.cast(
                        state[row, head, position, col + component], "float32"
                    )
                for component in T.unroll(width):
                    predicted[component] += saved[step, component] * keys[step]
            step_size = T.cast(beta[row, head], "float32")
            for component in T.unroll(width):
                for hop in T.unroll(3):
                    predicted[component] += T.shfl_xor(predicted[component], 16 >> hop)
                changes[component] = step_size * (
                    T.cast(v[row, head, col + component], "float32") - predicted[component]
                )
            for step in T.unroll(key_steps):
                position = step * key_lanes + key_lane
                for component in T.unroll(width):
                    saved[step, component] += keys[step] * changes[component]
                    result[component] += saved[step, component] * queries[step]
                for component in T.vectorized(width):
                    new_state[row, head, position, col + component] = T.cast(
                        saved[step, component], dtype
                    )
            for component in T.unroll(width):
                for hop in T.unroll(3):
                    result[component] += T.shfl_xor(result[component], 16 >> hop)
            if key_lane == 0:
                for component in T.vectorized(width):
                    output[row, head, col + component] = T.cast(result[component], dtype)

    return main


@functools.lru_cache(maxsize=64)
def delta_decode(batch, heads, dim_k, dim_v, dtype, block_v, threads):
    @tilelang.jit(out_idx=[-2, -1])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, heads, dim_k), dtype),
            k: T.Tensor((batch, heads, dim_k), dtype),
            v: T.Tensor((batch, heads, dim_v), dtype),
            beta: T.Tensor((batch, heads), dtype),
            state: T.Tensor((batch, heads, dim_k, dim_v), dtype),
            output: T.Tensor((batch, heads, dim_v), dtype),
            next_state: T.Tensor((batch, heads, dim_k, dim_v), dtype),
        ):
            with T.Kernel(T.ceildiv(dim_v, block_v), heads, batch, threads=threads) as (
                block,
                head,
                row,
            ):
                old = T.alloc_fragment((block_v,), "float32")
                result = T.alloc_fragment((block_v,), "float32")
                delta = T.alloc_fragment((block_v,), "float32")
                T.clear(old)
                T.clear(result)
                for index in T.serial(dim_k):
                    key = T.cast(k[row, head, index], "float32")
                    for offset in T.Parallel(block_v):
                        if block * block_v + offset < dim_v:
                            old[offset] += key * T.cast(
                                state[row, head, index, block * block_v + offset], "float32"
                            )
                for offset in T.Parallel(block_v):
                    if block * block_v + offset < dim_v:
                        delta[offset] = T.cast(beta[row, head], "float32") * (
                            T.cast(v[row, head, block * block_v + offset], "float32") - old[offset]
                        )
                for index in T.serial(dim_k):
                    key = T.cast(k[row, head, index], "float32")
                    query = T.cast(q[row, head, index], "float32")
                    for offset in T.Parallel(block_v):
                        if block * block_v + offset < dim_v:
                            updated = (
                                T.cast(state[row, head, index, block * block_v + offset], "float32")
                                + key * delta[offset]
                            )
                            next_state[row, head, index, block * block_v + offset] = T.cast(
                                updated, dtype
                            )
                            result[offset] += query * updated
                for offset in T.Parallel(block_v):
                    if block * block_v + offset < dim_v:
                        output[row, head, block * block_v + offset] = T.cast(result[offset], dtype)

        return main

    return build()
