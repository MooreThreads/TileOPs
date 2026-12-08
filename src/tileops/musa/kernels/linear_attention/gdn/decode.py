"""Vectorized MUSA Gated DeltaNet decode with key-major state."""

from dataclasses import replace

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E
from tileops._kernels.linear_attention.delta_decode import delta_decode_tl


def gdn_decode_program(kernel, config):
    """Lower the generic recurrence to MUSA without changing its argument contract."""
    decode = delta_decode_tl(
        kernel.batch,
        kernel.heads,
        kernel.value_heads,
        kernel.dim,
        kernel.scale,
        kernel.dtype_str,
        gated=True,
        gate_in_kernel=kernel.gate_in_kernel,
        beta_sigmoid=kernel.beta_sigmoid,
        allow_neg_eigval=kernel.allow_neg_eigval,
        l2norm=kernel.l2norm,
        has_initial_state=kernel.has_initial_state,
        state_v_first=kernel.state_v_first,
        threads=config["threads"],
        lane_group=config["lane_group"],
        pooled=kernel.pooled,
        rollback=kernel.rollback,
        varlen=kernel.varlen,
        tokens=kernel.tokens,
        drafts=kernel.drafts,
    )
    return replace(
        decode, target="musa", compile_flags=["-O3", "-DENABLE_BF16", "--use_fast_math"]
    )()


@tilelang.jit(out_idx=[-2, -1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def gdn_decode_vector(batch, heads, value_heads, dim, scale, dtype):
    width, value_lanes = 4, 4
    warps, warp_size = 4, 32
    key_lanes = warp_size // value_lanes
    key_steps = dim // key_lanes
    block_v = width * value_lanes
    value_tiles = dim // block_v
    heads_ratio = value_heads // heads
    token_shape = (batch, 1, heads, dim)
    value_shape = (batch, 1, value_heads, dim)
    head_shape = (batch, 1, value_heads)
    state_shape = (batch, value_heads, dim, dim)

    @T.prim_func
    def main(
        q: T.Tensor(token_shape, dtype),
        k: T.Tensor(token_shape, dtype),
        v: T.Tensor(value_shape, dtype),
        g: T.Tensor(head_shape, dtype),
        beta: T.Tensor(head_shape, dtype),
        state: T.Tensor(state_shape, "float32"),
        output: T.Tensor(value_shape, dtype),
        next_state: T.Tensor(state_shape, "float32"),
    ):
        with T.Kernel(value_tiles // warps, value_heads, batch, threads=warps * warp_size) as (
            tile,
            head,
            row,
        ):
            thread = T.get_thread_binding()
            lane = thread % warp_size
            key_lane = lane // value_lanes
            col = (tile * warps + thread // warp_size) * block_v + lane % value_lanes * width
            qk_head = head // heads_ratio
            saved = T.alloc_local((key_steps, width), "float32")
            keys = T.alloc_local((key_steps,), "float32")
            predicted = T.alloc_local((width,), "float32")
            changes = T.alloc_local((width,), "float32")
            result = T.alloc_local((width,), "float32")
            decay = T.exp2(T.cast(g[row, 0, head], "float32") * LOG2E)
            coeff = T.cast(beta[row, 0, head], "float32")
            for component in T.unroll(width):
                predicted[component] = 0.0
                result[component] = 0.0
            for step in T.unroll(key_steps):
                position = step * key_lanes + key_lane
                keys[step] = T.cast(k[row, 0, qk_head, position], "float32")
                for component in T.vectorized(width):
                    saved[step, component] = state[row, head, position, col + component]
                for component in T.unroll(width):
                    saved[step, component] *= decay
                    predicted[component] += saved[step, component] * keys[step]
            for component in T.unroll(width):
                for hop in T.unroll(3):
                    predicted[component] += T.shfl_xor(predicted[component], 16 >> hop)
                changes[component] = coeff * (
                    T.cast(v[row, 0, head, col + component], "float32") - predicted[component]
                )
            for step in T.unroll(key_steps):
                position = step * key_lanes + key_lane
                query = T.cast(q[row, 0, qk_head, position], "float32") * scale
                for component in T.unroll(width):
                    saved[step, component] += keys[step] * changes[component]
                    result[component] += query * saved[step, component]
                for component in T.vectorized(width):
                    next_state[row, head, position, col + component] = saved[step, component]
            for component in T.unroll(width):
                for hop in T.unroll(3):
                    result[component] += T.shfl_xor(result[component], 16 >> hop)
            if key_lane == 0:
                for component in T.vectorized(width):
                    output[row, 0, head, col + component] = T.cast(result[component], dtype)

    return main
