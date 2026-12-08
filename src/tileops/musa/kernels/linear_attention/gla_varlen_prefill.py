import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention.gla.call_spec import GLAFwdInterface, extents_refusal


@functools.lru_cache(maxsize=64)
def gla_varlen_prefill(seq_len, sequences, heads, dim_k, dim_v, scale, dtype, seeded):
    block_v = 32

    @tilelang.jit(out_idx=[-2, -1])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((1, seq_len, heads, dim_k), dtype),
            k: T.Tensor((1, seq_len, heads, dim_k), dtype),
            v: T.Tensor((1, seq_len, heads, dim_v), dtype),
            g: T.Tensor((1, seq_len, heads, dim_k), dtype),
            initial: T.Tensor((sequences, heads, dim_k, dim_v), "float32"),
            offsets: T.Tensor((sequences + 1,), "int64"),
            output: T.Tensor((1, seq_len, heads, dim_v), dtype),
            final: T.Tensor((sequences, heads, dim_k, dim_v), "float32"),
        ):
            with T.Kernel(T.ceildiv(dim_v, block_v), heads, sequences, threads=32) as (
                tile,
                head,
                sequence,
            ):
                state = T.alloc_shared((dim_k, block_v), "float32")
                accum = T.alloc_fragment((block_v,), "float32")
                for key, col in T.Parallel(dim_k, block_v):
                    if tile * block_v + col < dim_v:
                        if seeded:
                            state[key, col] = initial[sequence, head, key, tile * block_v + col]
                        else:
                            state[key, col] = 0
                T.sync_threads()
                for time in T.serial(offsets[sequence], offsets[sequence + 1]):
                    T.clear(accum)
                    for key in T.serial(dim_k):
                        decay = T.exp(T.cast(g[0, time, head, key], "float32"))
                        kval = T.cast(k[0, time, head, key], "float32")
                        qval = T.cast(q[0, time, head, key], "float32") * scale
                        for col in T.Parallel(block_v):
                            if tile * block_v + col < dim_v:
                                state[key, col] = state[key, col] * decay + kval * T.cast(
                                    v[0, time, head, tile * block_v + col], "float32"
                                )
                                accum[col] += qval * state[key, col]
                    for col in T.Parallel(block_v):
                        if tile * block_v + col < dim_v:
                            output[0, time, head, tile * block_v + col] = T.cast(accum[col], dtype)
                    T.sync_threads()
                for key, col in T.Parallel(dim_k, block_v):
                    if tile * block_v + col < dim_v:
                        final[sequence, head, key, tile * block_v + col] = state[key, col]

        return main

    return build()


class GLAVarlenPrefillFwdKernel(Kernel, GLAFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if not call.varlen or call.batch != 1:
            return "serves packed calls with batch 1"
        return extents_refusal(call)

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, q, k, v, g, initial_state=None, cu_seqlens=None, cu_seqlens_cpu=None):
        call = self.call
        if initial_state is None:
            initial_state = torch.empty(
                (call.num_sequences, call.heads, call.dim_k, call.dim_v),
                dtype=torch.float32,
                device=q.device,
            )
        program = gla_varlen_prefill(
            call.seq_len,
            call.num_sequences,
            call.heads,
            call.dim_k,
            call.dim_v,
            call.scale,
            str(call.dtype).removeprefix("torch."),
            call.has_initial_state,
        )
        return program(q, k, v, g, initial_state, cu_seqlens)
