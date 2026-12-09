import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention.call_spec import KDAFwdInterface


def read_state_pool(state, slots):
    if slots is None:
        return state
    return state.index_select(0, slots.clamp_min(0).long())


def write_state_pool(state, slots, final_state):
    if slots is None:
        return final_state
    rows = (slots >= 0).nonzero().flatten()
    state.index_copy_(0, slots.index_select(0, rows).long(), final_state.index_select(0, rows))
    return state


@functools.lru_cache(maxsize=64)
def kda_prefill(
    batch,
    length,
    heads,
    value_heads,
    dim,
    sequences,
    dtype,
    scale,
    seeded,
    norm,
    varlen,
    raw_gate,
    has_bias,
    lower_bound,
):
    block_v = 32
    head_group = value_heads // heads
    accum_dtype = "float64" if raw_gate else "float32"

    @tilelang.jit(out_idx=[-2, -1])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, length, heads, dim), dtype),
            k: T.Tensor((batch, length, heads, dim), dtype),
            v: T.Tensor((batch, length, value_heads, dim), dtype),
            g: T.Tensor((batch, length, value_heads, dim), dtype),
            beta: T.Tensor((batch, length, value_heads), dtype),
            initial: T.Tensor((sequences, value_heads, dim, dim), "float32"),
            offsets: T.Tensor((sequences + 1,), "int64"),
            a_log: T.Tensor((value_heads,), "float32"),
            bias: T.Tensor((value_heads * dim,), "float32"),
            output: T.Tensor((batch, length, value_heads, dim), dtype),
            final: T.Tensor((sequences, value_heads, dim, dim), "float32"),
        ):
            with T.Kernel(T.ceildiv(dim, block_v), value_heads, sequences, threads=128) as (
                tile,
                value_head,
                sequence,
            ):
                state = T.alloc_shared((dim, block_v), accum_dtype)
                q_shared = T.alloc_shared((dim,), accum_dtype)
                k_shared = T.alloc_shared((dim,), accum_dtype)
                decay_shared = T.alloc_shared((dim,), accum_dtype)
                q_sum = T.alloc_shared((1,), accum_dtype)
                k_sum = T.alloc_shared((1,), accum_dtype)
                thread = T.get_thread_binding()
                for key, col in T.Parallel(dim, block_v):
                    if tile * block_v + col < dim:
                        state[key, col] = (
                            initial[sequence, value_head, key, tile * block_v + col]
                            if seeded
                            else 0.0
                        )
                T.sync_threads()
                start = offsets[sequence] if varlen else 0
                end = offsets[sequence + 1] if varlen else length
                row = 0 if varlen else sequence
                head = value_head // head_group
                for time in T.serial(start, end):
                    if norm:
                        if thread == 0:
                            q_acc = T.alloc_var(accum_dtype, 0.0)
                            k_acc = T.alloc_var(accum_dtype, 0.0)
                            for key in T.serial(dim):
                                qval = T.cast(q[row, time, head, key], accum_dtype)
                                kval = T.cast(k[row, time, head, key], accum_dtype)
                                q_acc += qval * qval
                                k_acc += kval * kval
                            q_sum[0] = q_acc
                            k_sum[0] = k_acc
                        T.sync_threads()
                    for key in T.Parallel(dim):
                        q_shared[key] = T.cast(q[row, time, head, key], accum_dtype) * (
                            T.rsqrt(q_sum[0] + 1e-6) if norm else 1.0
                        )
                        k_shared[key] = T.cast(k[row, time, head, key], accum_dtype) * (
                            T.rsqrt(k_sum[0] + 1e-6) if norm else 1.0
                        )
                        gate = T.cast(g[row, time, value_head, key], accum_dtype)
                        if raw_gate:
                            if has_bias:
                                gate += T.cast(bias[value_head * dim + key], accum_dtype)
                            rate = T.exp(T.cast(a_log[value_head], accum_dtype))
                            if lower_bound is None:
                                gate = T.if_then_else(
                                    gate < -20.0,
                                    -T.exp(T.cast(a_log[value_head], accum_dtype) + gate),
                                    -rate
                                    * T.if_then_else(
                                        gate > 20.0, gate, T.log1p(T.exp(T.min(gate, 20.0)))
                                    ),
                                )
                            else:
                                magnitude = T.exp(
                                    T.cast(a_log[value_head], accum_dtype) + T.log(T.abs(gate))
                                )
                                scaled_gate = T.if_then_else(gate > 0.0, magnitude, -magnitude)
                                gate = T.if_then_else(
                                    gate == 0.0,
                                    lower_bound * 0.5,
                                    lower_bound / (1.0 + T.exp(-scaled_gate)),
                                )
                        decay_shared[key] = T.exp(gate)
                    T.sync_threads()
                    for col in T.Parallel(block_v):
                        if tile * block_v + col < dim:
                            prediction = T.alloc_var(accum_dtype, 0.0)
                            for key in T.serial(dim):
                                state[key, col] *= decay_shared[key]
                                prediction += k_shared[key] * state[key, col]
                            step = T.cast(beta[row, time, value_head], accum_dtype)
                            delta = (
                                T.cast(v[row, time, value_head, tile * block_v + col], accum_dtype)
                                - prediction
                            ) * step
                            result = T.alloc_var(accum_dtype, 0.0)
                            for key in T.serial(dim):
                                state[key, col] += k_shared[key] * delta
                                result += q_shared[key] * state[key, col]
                            output[row, time, value_head, tile * block_v + col] = result * scale
                    T.sync_threads()
                for key, col in T.Parallel(dim, block_v):
                    if tile * block_v + col < dim:
                        final[sequence, value_head, key, tile * block_v + col] = state[key, col]

        return main

    return build()


class KDAPrefillFwdKernel(Kernel, KDAFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.rollback:
            return "prefill keeps one state per sequence; rollback is served by the decode kernel"
        reason = call.chunk_refusal
        if reason is not None:
            return reason
        if call.seq_len <= 1:
            return "serves prefill only"
        return None

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(
        self,
        q,
        k,
        v,
        g,
        beta,
        initial_state=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        A_log=None,
        dt_bias=None,
        state_indices=None,
        num_accepted_tokens=None,
    ):
        del cu_seqlens_cpu
        call = self.call
        state = read_state_pool(initial_state, state_indices)
        if state is None:
            state = torch.empty(
                (call.sequences, call.value_heads, call.dim_k, call.dim_v),
                dtype=torch.float32,
                device=q.device,
            )
        elif call.state_v_first:
            state = state.transpose(-1, -2).contiguous()
        offsets = (
            cu_seqlens
            if cu_seqlens is not None
            else torch.empty(call.sequences + 1, dtype=torch.int64, device=q.device)
        )
        a_log = (
            A_log
            if A_log is not None
            else torch.empty(call.value_heads, dtype=torch.float32, device=q.device)
        )
        bias = (
            dt_bias
            if dt_bias is not None
            else torch.empty(call.value_heads * call.dim_k, dtype=torch.float32, device=q.device)
        )
        program = kda_prefill(
            call.batch,
            call.seq_len,
            call.heads,
            call.value_heads,
            call.dim_k,
            call.sequences,
            str(call.dtype).removeprefix("torch."),
            call.scale,
            call.has_initial_state,
            call.l2norm,
            call.varlen,
            call.gate_in_kernel,
            call.has_dt_bias,
            call.lower_bound,
        )
        output, final_state = program(q, k, v, g, beta, state, offsets, a_log, bias)
        if call.state_v_first:
            final_state = final_state.transpose(-1, -2).contiguous()
        return output, write_state_pool(initial_state, state_indices, final_state)
