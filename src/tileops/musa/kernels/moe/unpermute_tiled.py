"""Tiled MP31 gather and weighted reduction for staged MoE post-permute."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS, VECTOR_ACCESS_BYTES, WARP_LANES
from tileops.musa.kernels.constants import MAX_GRID_X_BLOCKS


def tiled_launch_shape(kernel):
    hidden = kernel.hidden_size
    max_vector = VECTOR_ACCESS_BYTES // kernel.dtype.itemsize
    if not (
        kernel.build_target.arch == 31
        and kernel.num_tokens > 0
        and 0 < kernel.materialized_rows * hidden < (1 << 31)
        and 0 < kernel.top_k <= WARP_LANES // 4
    ):
        return None
    if hidden in (WARP_LANES, 2 * WARP_LANES, 4 * WARP_LANES):
        token_group = 2
        if (kernel.num_tokens + token_group - 1) // token_group <= MAX_GRID_YZ_BLOCKS:
            return WARP_LANES, hidden // WARP_LANES, token_group, min(kernel.top_k, 2)

    threads = 2 * WARP_LANES
    width = threads * max_vector
    if (
        kernel.num_tokens < 2 * kernel.sm_count
        and kernel.num_tokens <= MAX_GRID_YZ_BLOCKS
        and hidden % width == 0
        and 0 < hidden // width <= MAX_GRID_X_BLOCKS
        and kernel.num_tokens * (hidden // width) >= 2 * kernel.sm_count
    ):
        return threads, max_vector, 1, 1
    return None


@functools.lru_cache(maxsize=32)
def make_tiled_unpermute(
    num_tokens,
    top_k,
    hidden_size,
    materialized_rows,
    dtype,
    scaling,
    has_residual,
    threads,
    vector,
    token_group,
    prefetch,
    clamp_index,
):
    width = threads * vector
    assert hidden_size % width == 0

    @tilelang.jit(
        target="musa",
        out_idx=[],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: clamp_index},
    )
    def build():
        @T.macro
        def reduce_tokens(expert_output, inverse_indices, topk_weights, residual, output):
            with T.Kernel(
                hidden_size // width,
                T.ceildiv(num_tokens, token_group),
                threads=threads * token_group,
            ) as (
                block,
                token_tile,
            ):
                thread = T.get_thread_binding()
                token = token_tile * token_group + thread // threads
                start = block * width + thread % threads * vector
                acc = T.alloc_local((vector,), "float32")
                values = T.alloc_local((prefetch, vector), dtype)
                indices = T.alloc_local((prefetch,), "int32")
                weights = T.alloc_local((prefetch,), "float32")
                result = T.alloc_local((vector,), dtype)

                if token < num_tokens:
                    for item in T.unroll(vector):
                        acc[item] = 0.0

                    for group in T.unroll(T.ceildiv(top_k, prefetch)):
                        for stage in T.unroll(prefetch):
                            route = group * prefetch + stage
                            if route < top_k:
                                indices[stage] = inverse_indices[token * top_k + route]
                                weights[stage] = topk_weights[token, route]

                        for stage in T.unroll(prefetch):
                            if group * prefetch + stage < top_k:
                                row = indices[stage]
                                valid = T.cast(row, "uint32") < T.uint32(materialized_rows)
                                if clamp_index:
                                    safe_row = T.if_then_else(valid, row, 0)
                                    for item in T.vectorized(vector):
                                        values[stage, item] = expert_output[safe_row, start + item]
                                elif valid:
                                    for item in T.vectorized(vector):
                                        values[stage, item] = expert_output[row, start + item]

                        for stage in T.unroll(prefetch):
                            if group * prefetch + stage < top_k:
                                in_range = T.cast(indices[stage], "uint32") < T.uint32(
                                    materialized_rows
                                )
                                if clamp_index:
                                    for item in T.unroll(vector):
                                        product = (
                                            T.cast(values[stage, item], "float32") * weights[stage]
                                        )
                                        acc[item] = T.if_then_else(
                                            in_range, acc[item] + product, acc[item]
                                        )
                                elif in_range:
                                    for item in T.unroll(vector):
                                        acc[item] += (
                                            T.cast(values[stage, item], "float32") * weights[stage]
                                        )

                    for item in T.unroll(vector):
                        value = acc[item] * T.float32(scaling)
                        if residual is not None:
                            value += T.cast(residual[token, start + item], "float32")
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

    return build()
