"""MUSA KDA speculative verification over a pool of token states."""

from dataclasses import replace
from math import gcd

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import LOG2E, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention.call_spec import KDAFwdInterface
from tileops._kernels.linear_attention.channel_gate import log_decay
from tileops._kernels.linear_attention.delta_decode import decode_launch, key_of
from tileops._kernels.linear_attention.prefill_common import L2NORM_EPS
from tileops.musa.kernels.linear_attention.kda.mcc_programs import _MCC_COMPILE_FLAGS


@target_cache(maxsize=32)
@tilelang.jit(
    out_idx=[-1],
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    target="musa",
    compile_flags=_MCC_COMPILE_FLAGS,
)
def rollback_program(
    batch, tokens, sequences, heads, value_heads, dim, dtype, scale, l2norm, state_v_first,
    varlen, gate_in_kernel, has_dt_bias, lower_bound, beta_sigmoid, allow_neg_eigval, threads,
    lane_group,
):  # fmt: skip
    pool = T.dynamic("pool")
    drafts = T.dynamic("drafts")
    value_tile = threads // lane_group
    tiles = dim // value_tile
    key_count = dim // lane_group
    vector = gcd(key_count, 4)
    group = value_heads // heads
    query_shape = (batch, tokens, heads, dim)
    value_shape = (batch, tokens, value_heads, dim)

    def key_index(rank, index):
        return (
            key_of(rank, index, lane_group, vector) if state_v_first else rank * key_count + index
        )

    @T.macro
    def inverse_norm(row, thread):
        norm = T.alloc_var("float32", init=0.0)
        for chunk in T.unroll(dim // WARP_LANES):
            channel = thread % WARP_LANES + chunk * WARP_LANES
            norm += row[channel] * row[channel]
        for stage in T.unroll(WARP_SHUFFLE_STAGES):
            norm += T.shfl_xor(norm, 1 << stage, width=WARP_LANES)
        return T.rsqrt(norm + L2NORM_EPS)

    @T.prim_func
    def main(
        q: T.Tensor(query_shape, dtype),
        k: T.Tensor(query_shape, dtype),
        v: T.Tensor(value_shape, dtype),
        g: T.Tensor(value_shape, dtype),
        beta: T.Tensor((batch, tokens, value_heads), dtype),
        state: T.Tensor((pool, value_heads, dim, dim), "float32"),
        slots: T.Tensor((sequences, drafts), "int32"),
        accepted: T.Tensor((sequences,), "int32"),
        offsets: T.Tensor((sequences + 1,) if varlen else (sequences,), "int64" if varlen else "int32"),
        a_log: T.Tensor((value_heads,) if gate_in_kernel else (1,), "float32"),
        dt_bias: T.Tensor((value_heads * dim,) if has_dt_bias else ((value_heads,) if gate_in_kernel else (1,)), "float32"),
        output: T.Tensor(value_shape, dtype),
    ):  # fmt: skip
        with T.Kernel(sequences * value_heads * tiles, threads=threads) as block:
            thread = T.get_thread_binding()
            sequence = block // (tiles * value_heads)
            head = block // tiles % value_heads
            query_head = head // group
            row = block % tiles * value_tile + thread // lane_group
            rank = thread % lane_group
            batch_row = 0 if varlen else sequence
            first = offsets[sequence] if varlen else 0
            end = offsets[sequence + 1] if varlen else tokens
            origin = T.cast(slots[sequence, accepted[sequence] - 1], "int64")
            carried = T.alloc_local((key_count,), "float32")
            query = T.alloc_shared((dim,), "float32")
            key = T.alloc_shared((dim,), "float32")
            decay = T.alloc_shared((dim,), "float32")
            old = T.alloc_var("float32")
            out = T.alloc_var("float32")
            if origin >= 0 and first < end:
                if state_v_first:
                    for run in T.unroll(key_count // vector):
                        for element in T.vectorized(vector):
                            index = run * vector + element
                            carried[index] = state[origin, head, row, key_index(rank, index)]
                else:
                    for index in T.unroll(key_count):
                        carried[index] = state[origin, head, key_index(rank, index), row]
                for token in T.serial(first, end):
                    T.sync_threads()
                    for step in T.unroll(T.ceildiv(dim, threads)):
                        channel = thread + step * threads
                        query[channel] = T.cast(q[batch_row, token, query_head, channel], "float32")
                        key[channel] = T.cast(k[batch_row, token, query_head, channel], "float32")
                        gate = T.cast(g[batch_row, token, head, channel], "float32")
                        if gate_in_kernel:
                            bias = dt_bias[head * dim + channel] if has_dt_bias else 0.0
                            decay[channel] = T.exp2(
                                log_decay(gate, a_log[head], bias, lower_bound) * LOG2E
                            )
                        else:
                            decay[channel] = T.exp2(gate * LOG2E)
                    T.sync_threads()
                    key_gain = inverse_norm(key, thread) if l2norm else 1.0
                    query_gain = inverse_norm(query, thread) * scale if l2norm else scale
                    old = 0.0
                    for index in T.unroll(key_count):
                        channel = key_index(rank, index)
                        carried[index] *= decay[channel]
                        old += carried[index] * (key[channel] * key_gain)
                    for stage in T.unroll(lane_group.bit_length() - 1):
                        old += T.shfl_xor(old, 1 << stage, width=lane_group)
                    strength = T.cast(beta[batch_row, token, head], "float32")
                    if beta_sigmoid:
                        strength = (2.0 if allow_neg_eigval else 1.0) / (1.0 + T.exp(-strength))
                    update = strength * (T.cast(v[batch_row, token, head, row], "float32") - old)
                    out = 0.0
                    for index in T.unroll(key_count):
                        channel = key_index(rank, index)
                        carried[index] += (key[channel] * key_gain) * update
                        out += carried[index] * (query[channel] * query_gain)
                    target = T.cast(slots[sequence, token - first], "int64")
                    if target >= 0:
                        if state_v_first:
                            for run in T.unroll(key_count // vector):
                                for element in T.vectorized(vector):
                                    index = run * vector + element
                                    state[target, head, row, key_index(rank, index)] = carried[
                                        index
                                    ]
                        else:
                            for index in T.unroll(key_count):
                                state[target, head, key_index(rank, index), row] = carried[index]
                    for stage in T.unroll(lane_group.bit_length() - 1):
                        out += T.shfl_xor(out, 1 << stage, width=lane_group)
                    if rank == 0:
                        output[batch_row, token, head, row] = T.cast(out, dtype)
            elif rank == 0:
                for token in T.serial(first, end):
                    output[batch_row, token, head, row] = T.cast(0, dtype)

    return main


class MusaKDARollbackFwdKernel(Kernel, KDAFwdInterface):
    """Advance a sequence in registers, committing each token to its own pool slot."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    preferred_over = frozenset({"kda_recurrent_decode_musa"})

    @classmethod
    def refusal(cls, call):
        if not call.rollback:
            return "requires num_accepted_tokens"
        if not call.pooled or not call.has_initial_state:
            return "requires a caller-owned state pool"
        return replace(
            call, rollback=False, beta_sigmoid=False, allow_neg_eigval=False
        ).chunk_refusal

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(spec=call, device_index=call.device_index)

    def __init__(self, spec, *, device_index=None):
        super().__init__(device_index=device_index)
        self.call = spec

    def _compile(self, config):
        call = self.call
        launch = decode_launch(
            call.sequences,
            call.value_heads,
            call.dim_k,
            call.state_v_first,
            self.build_target.sm_count,
        )
        return rollback_program(
            call.batch, call.seq_len, call.sequences, call.heads, call.value_heads, call.dim_k,
            self.dtype_to_str(call.dtype), call.scale, call.l2norm, call.state_v_first, call.varlen,
            call.gate_in_kernel, call.gate_in_kernel and call.has_dt_bias, call.lower_bound, call.beta_sigmoid,
            call.allow_neg_eigval, **launch,
        )  # fmt: skip

    def forward(
        self, q, k, v, g, beta, initial_state=None, cu_seqlens=None, cu_seqlens_cpu=None,
        A_log=None, dt_bias=None, state_indices=None, num_accepted_tokens=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        offsets = cu_seqlens if self.call.varlen else num_accepted_tokens
        a_log = A_log if self.call.gate_in_kernel else initial_state.view(-1)[:1]
        bias = dt_bias if self.call.gate_in_kernel and self.call.has_dt_bias else a_log
        program = self.program(self._compile)
        output = program(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            state_indices,
            num_accepted_tokens,
            offsets,
            a_log,
            bias,
        )
        return output, initial_state
