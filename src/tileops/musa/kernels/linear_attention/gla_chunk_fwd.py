import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention.call_spec import GLAChunkFwdInterface
from tileops._kernels.linear_attention.gla.chunk_fwd import GLAChunkFwdKernel as BaseKernel


@functools.lru_cache(maxsize=64)
def gla_chunk_fwd(batch, seq_len, heads, dim_k, dim_v, chunk_size, scale, dtype, seeded):
    block_v = 32
    chunks = seq_len // chunk_size

    @tilelang.jit(out_idx=[-3, -2, -1])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, seq_len, heads, dim_k), dtype),
            k: T.Tensor((batch, seq_len, heads, dim_k), dtype),
            v: T.Tensor((batch, seq_len, heads, dim_v), dtype),
            g: T.Tensor((batch, seq_len, heads, dim_k), dtype),
            initial: T.Tensor((batch, heads, dim_k, dim_v), "float32"),
            output: T.Tensor((batch, seq_len, heads, dim_v), dtype),
            final: T.Tensor((batch, heads, dim_k, dim_v), "float32"),
            history: T.Tensor((batch, chunks + 1, heads, dim_k, dim_v), "float32"),
        ):
            with T.Kernel(T.ceildiv(dim_v, block_v), heads, batch, threads=32) as (bv, head, row):
                state = T.alloc_shared((dim_k, block_v), "float32")
                accum = T.alloc_fragment((block_v,), "float32")
                for init_key, init_col in T.Parallel(dim_k, block_v):
                    if bv * block_v + init_col < dim_v:
                        if seeded:
                            state[init_key, init_col] = initial[
                                row, head, init_key, bv * block_v + init_col
                            ]
                        else:
                            state[init_key, init_col] = 0
                        history[row, 0, head, init_key, bv * block_v + init_col] = state[
                            init_key, init_col
                        ]
                for chunk in T.serial(chunks):
                    for step in T.serial(chunk_size):
                        time = chunk * chunk_size + step
                        T.clear(accum)
                        for key in T.serial(dim_k):
                            decay = T.exp(T.cast(g[row, time, head, key], "float32"))
                            kval = T.cast(k[row, time, head, key], "float32")
                            qval = T.cast(q[row, time, head, key], "float32") * scale
                            for col in T.Parallel(block_v):
                                if bv * block_v + col < dim_v:
                                    state[key, col] = state[key, col] * decay + kval * T.cast(
                                        v[row, time, head, bv * block_v + col], "float32"
                                    )
                                    accum[col] += qval * state[key, col]
                        for col in T.Parallel(block_v):
                            if bv * block_v + col < dim_v:
                                output[row, time, head, bv * block_v + col] = T.cast(
                                    accum[col], dtype
                                )
                    for history_key, history_col in T.Parallel(dim_k, block_v):
                        if bv * block_v + history_col < dim_v:
                            history[
                                row, chunk + 1, head, history_key, bv * block_v + history_col
                            ] = state[history_key, history_col]
                for final_key, final_col in T.Parallel(dim_k, block_v):
                    if bv * block_v + final_col < dim_v:
                        final[row, head, final_key, bv * block_v + final_col] = state[
                            final_key, final_col
                        ]

        return main

    return build()


class GLAChunkFwdKernel(Kernel, GLAChunkFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    @classmethod
    def refusal(cls, call):
        return BaseKernel.region_refusal(call.dim_k, call.dim_v, call.chunk_size)

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__()
        self.call = call
        self.init_config()

    @property
    def default_config(self):
        return {}

    def forward(self, q, k, v, g, initial_state=None):
        call = self.call
        if initial_state is None:
            initial_state = torch.empty(
                (call.batch, call.heads, call.dim_k, call.dim_v),
                device=q.device,
                dtype=torch.float32,
            )
        program = gla_chunk_fwd(
            call.batch,
            call.seq_len,
            call.heads,
            call.dim_k,
            call.dim_v,
            call.chunk_size,
            call.scale,
            str(call.dtype).split(".")[-1],
            call.has_initial_state,
        )
        return program(q, k, v, g, initial_state)
