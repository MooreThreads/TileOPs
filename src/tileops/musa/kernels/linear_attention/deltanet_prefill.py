import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention.call_spec import DeltaNetFwdInterface
from tileops._kernels.linear_attention.deltanet.dense_prefill import DeltaNetDensePrefillFwdKernel


@functools.lru_cache(maxsize=64)
def deltanet_prefill(
    batch, length, heads, dim, sequences, dtype, scale, seeded, normalized, varlen
):
    block_v = 32

    @tilelang.jit(out_idx=[-2, -1])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, length, heads, dim), dtype),
            k: T.Tensor((batch, length, heads, dim), dtype),
            v: T.Tensor((batch, length, heads, dim), dtype),
            beta: T.Tensor((batch, length, heads), dtype),
            initial: T.Tensor((sequences, heads, dim, dim), "float32"),
            offsets: T.Tensor((sequences + 1,), "int64"),
            output: T.Tensor((batch, length, heads, dim), dtype),
            final: T.Tensor((sequences, heads, dim, dim), "float32"),
        ):
            with T.Kernel(T.ceildiv(dim, block_v), heads, sequences, threads=128) as (
                tile,
                head,
                sequence,
            ):
                state = T.alloc_shared((dim, block_v), "float32")
                for key, col in T.Parallel(dim, block_v):
                    if tile * block_v + col < dim:
                        state[key, col] = (
                            initial[sequence, head, key, tile * block_v + col] if seeded else 0.0
                        )
                start = offsets[sequence] if varlen else 0
                end = offsets[sequence + 1] if varlen else length
                row = 0 if varlen else sequence
                for time in T.serial(start, end):
                    for col in T.Parallel(block_v):
                        if tile * block_v + col < dim:
                            qnorm = T.alloc_var("float32", 0.0)
                            knorm = T.alloc_var("float32", 0.0)
                            if normalized:
                                for key in T.serial(dim):
                                    qval = T.cast(q[row, time, head, key], "float32")
                                    kval = T.cast(k[row, time, head, key], "float32")
                                    qnorm += qval * qval
                                    knorm += kval * kval
                                qnorm = T.rsqrt(qnorm + 1e-6)
                                knorm = T.rsqrt(knorm + 1e-6)
                            else:
                                qnorm = 1.0
                                knorm = 1.0
                            prediction = T.alloc_var("float32", 0.0)
                            for key in T.serial(dim):
                                prediction += (
                                    T.cast(k[row, time, head, key], "float32")
                                    * knorm
                                    * state[key, col]
                                )
                            delta = (
                                T.cast(v[row, time, head, tile * block_v + col], "float32")
                                - prediction
                            ) * T.cast(beta[row, time, head], "float32")
                            result = T.alloc_var("float32", 0.0)
                            for key in T.serial(dim):
                                updated = (
                                    state[key, col]
                                    + T.cast(k[row, time, head, key], "float32") * knorm * delta
                                )
                                state[key, col] = updated
                                result += (
                                    T.cast(q[row, time, head, key], "float32") * qnorm * updated
                                )
                            output[row, time, head, tile * block_v + col] = result * scale
                for key, col in T.Parallel(dim, block_v):
                    if tile * block_v + col < dim:
                        final[sequence, head, key, tile * block_v + col] = state[key, col]

        return main

    return build()


class DeltaNetChunkPrefillFwdKernel(Kernel, DeltaNetFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        return DeltaNetDensePrefillFwdKernel.refusal(call)

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        self.init_config()

    @property
    def default_config(self):
        return {}

    def forward(self, q, k, v, beta, initial_state=None, cu_seqlens=None, cu_seqlens_cpu=None):
        call = self.call
        if initial_state is None:
            initial_state = torch.empty(
                (call.num_sequences, call.heads, call.dim_k, call.dim_v),
                dtype=torch.float32,
                device=q.device,
            )
        offsets = (
            cu_seqlens
            if cu_seqlens is not None
            else torch.empty(call.num_sequences + 1, dtype=torch.int64, device=q.device)
        )
        program = deltanet_prefill(
            call.batch,
            call.seq_len,
            call.heads,
            call.dim_k,
            call.num_sequences,
            str(call.dtype).removeprefix("torch."),
            call.scale,
            call.has_initial_state,
            call.l2norm,
            call.varlen,
        )
        return program(q, k, v, beta, initial_state, offsets)
