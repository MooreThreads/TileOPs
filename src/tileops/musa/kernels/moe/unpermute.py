import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS, VECTOR_ACCESS_BYTES, WARP_LANES
from tileops.musa.kernels.constants import MAX_GRID_X_BLOCKS
from tileops.musa.kernels.moe.unpermute_tiled import make_tiled_unpermute, tiled_launch_shape


@functools.lru_cache(maxsize=32)
def make_unpermute_kernel(
    num_tokens, top_k, hidden_size, materialized_rows, dtype, scaling, has_residual
):
    block_width = 128 if hidden_size <= 128 else 256

    @tilelang.jit(out_idx=[])
    def build():
        @T.macro
        def reduce_tokens(expert_output, inverse_indices, topk_weights, residual, output):
            with T.Kernel(num_tokens, T.ceildiv(hidden_size, block_width), threads=128) as (
                token,
                block,
            ):
                acc = T.alloc_fragment((block_width,), "float32")
                T.clear(acc)
                for route in T.serial(top_k):
                    index = inverse_indices[token * top_k + route]
                    weight = topk_weights[token, route]
                    for offset in T.Parallel(block_width):
                        column = block * block_width + offset
                        if index >= 0 and index < materialized_rows and column < hidden_size:
                            acc[offset] += T.Cast("float32", expert_output[index, column]) * weight
                for offset in T.Parallel(block_width):
                    column = block * block_width + offset
                    if column < hidden_size:
                        value = acc[offset] * T.float32(scaling)
                        if residual is not None:
                            value = value + T.Cast("float32", residual[token, column])
                        output[token, column] = T.Cast(dtype, value)

        if has_residual:

            @T.prim_func
            def with_residual(
                expert_output: T.Tensor((materialized_rows, hidden_size), dtype),
                inverse_indices: T.Tensor((num_tokens * top_k,), "int32"),
                topk_weights: T.Tensor((num_tokens, top_k), "float32"),
                residual: T.Tensor((num_tokens, hidden_size), dtype),
                output: T.Tensor((num_tokens, hidden_size), dtype),
            ):
                reduce_tokens(expert_output, inverse_indices, topk_weights, residual, output)

            return with_residual

        @T.prim_func
        def main(
            expert_output: T.Tensor((materialized_rows, hidden_size), dtype),
            inverse_indices: T.Tensor((num_tokens * top_k,), "int32"),
            topk_weights: T.Tensor((num_tokens, top_k), "float32"),
            output: T.Tensor((num_tokens, hidden_size), dtype),
        ):
            reduce_tokens(expert_output, inverse_indices, topk_weights, None, output)

        return main

    return build()


@tilelang.jit(target="musa", out_idx=[])
def _make_vector_unpermute(
    num_tokens, top_k, hidden_size, materialized_rows, dtype, scaling, has_residual, threads, vector
):
    width = threads * vector

    @T.macro
    def reduce_tokens(expert_output, inverse_indices, topk_weights, residual, output):
        with T.Kernel(hidden_size // width, num_tokens, threads=threads) as (block, token):
            start = block * width + T.get_thread_binding() * vector
            acc = T.alloc_local((vector,), "float32")
            values = T.alloc_local((vector,), dtype)
            residual_values = T.alloc_local((vector,), dtype)
            result = T.alloc_local((vector,), dtype)

            if residual is not None:
                for item in T.vectorized(vector):
                    residual_values[item] = residual[token, start + item]
            for item in T.unroll(vector):
                acc[item] = 0.0

            for route in T.unroll(top_k):
                row = inverse_indices[token * top_k + route]
                if row >= 0 and row < materialized_rows:
                    weight = topk_weights[token, route]
                    for item in T.vectorized(vector):
                        values[item] = expert_output[row, start + item]
                    for item in T.unroll(vector):
                        acc[item] = acc[item] + T.cast(values[item], "float32") * weight

            for item in T.unroll(vector):
                value = acc[item] * T.float32(scaling)
                if residual is not None:
                    value = value + T.cast(residual_values[item], "float32")
                result[item] = T.cast(value, dtype)
            for item in T.vectorized(vector):
                output[token, start + item] = result[item]

    if has_residual:

        @T.prim_func
        def with_residual(
            expert_output: T.Tensor((materialized_rows, hidden_size), dtype),
            inverse_indices: T.Tensor((num_tokens * top_k,), "int32"),
            topk_weights: T.Tensor((num_tokens, top_k), "float32"),
            residual: T.Tensor((num_tokens, hidden_size), dtype),
            output: T.Tensor((num_tokens, hidden_size), dtype),
        ):
            reduce_tokens(expert_output, inverse_indices, topk_weights, residual, output)

        return with_residual

    @T.prim_func
    def main(
        expert_output: T.Tensor((materialized_rows, hidden_size), dtype),
        inverse_indices: T.Tensor((num_tokens * top_k,), "int32"),
        topk_weights: T.Tensor((num_tokens, top_k), "float32"),
        output: T.Tensor((num_tokens, hidden_size), dtype),
    ):
        reduce_tokens(expert_output, inverse_indices, topk_weights, None, output)

    return main


def compile_unpermute(kernel, config):
    args = (
        kernel.num_tokens,
        kernel.top_k,
        kernel.hidden_size,
        kernel.materialized_rows,
        kernel.dtype_str,
        kernel.scaling,
        kernel.has_residual,
    )
    tiled = tiled_launch_shape(kernel)
    if tiled is not None:
        threads, vector, token_group, prefetch = tiled
        program = make_tiled_unpermute(
            *args, threads, vector, token_group, prefetch, clamp_index=token_group > 1
        )
    else:
        threads = config["threads"]
        vector = VECTOR_ACCESS_BYTES // kernel.dtype.itemsize
        width = threads * vector
        if (
            kernel.num_tokens < 2 * kernel.sm_count
            or kernel.num_tokens > MAX_GRID_YZ_BLOCKS
            or kernel.hidden_size % width
            or not 0 < kernel.hidden_size // width <= MAX_GRID_X_BLOCKS
            or kernel.top_k > WARP_LANES // 4
        ):
            return make_unpermute_kernel(*args)
        program = _make_vector_unpermute(*args, threads, vector)

    alignment = vector * kernel.dtype.itemsize
    fallback = None

    def run_vector(expert_output, inverse_indices, topk_weights, *tail):
        nonlocal fallback
        if all(buffer.data_ptr() % alignment == 0 for buffer in (expert_output, *tail)):
            return program(expert_output, inverse_indices, topk_weights, *tail)
        if fallback is None:
            fallback = make_unpermute_kernel(*args)
        return fallback(expert_output, inverse_indices, topk_weights, *tail)

    return run_vector
