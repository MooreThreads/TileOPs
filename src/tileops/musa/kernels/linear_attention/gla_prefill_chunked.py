"""TileLang chunked GLA inference prefill on MUSA."""

from functools import lru_cache

import tilelang
import torch
from tilelang import language as T

from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention.call_spec import GLAChunkCall, head_count_refusal
from tileops._kernels.linear_attention.gla.call_spec import GLAFwdInterface
from tileops._kernels.linear_attention.gla.chunk_fwd import GLAChunkFwdKernel
from tileops.musa.kernels.linear_attention.gla_chunk_fwd_intree import MusaGLAChunkFwdKernel

CHUNK = 64


@lru_cache(maxsize=64)
def _pad_inputs(batch, rows, covered, heads, dim_k, dim_v, dtype):
    key_width, value_width = heads * dim_k, heads * dim_v
    block = 256
    tiles_per_row = (max(key_width, value_width) + block - 1) // block

    @tilelang.jit(out_idx=[-4, -3, -2, -1])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, rows, key_width), dtype),
            k: T.Tensor((batch, rows, key_width), dtype),
            v: T.Tensor((batch, rows, value_width), dtype),
            g: T.Tensor((batch, rows, key_width), dtype),
            qp: T.Tensor((batch, covered, key_width), dtype),
            kp: T.Tensor((batch, covered, key_width), dtype),
            vp: T.Tensor((batch, covered, value_width), dtype),
            gp: T.Tensor((batch, covered, key_width), dtype),
        ):
            with T.Kernel(batch * covered * tiles_per_row, threads=128) as (tile_id,):
                item = tile_id // (covered * tiles_per_row)
                row = tile_id // tiles_per_row % covered
                tile = tile_id % tiles_per_row
                if row < rows:
                    for lane in T.Parallel(block):
                        col = tile * block + lane
                        if col < key_width:
                            qp[item, row, col] = q[item, row, col]
                            kp[item, row, col] = k[item, row, col]
                            gp[item, row, col] = g[item, row, col]
                        if col < value_width:
                            vp[item, row, col] = v[item, row, col]
                else:
                    for lane in T.Parallel(block):
                        col = tile * block + lane
                        if col < key_width:
                            qp[item, row, col] = 0
                            kp[item, row, col] = 0
                            gp[item, row, col] = 0
                        if col < value_width:
                            vp[item, row, col] = 0

        return main

    return build()


@lru_cache(maxsize=64)
def _inference_state_walk(batch, heads, chunks, dim_k, dim_v, seeded):
    threads = 128
    state_rows = min(8, dim_k)
    state_tiles = dim_k // state_rows

    @tilelang.jit(
        out_idx=[-2, -1],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )
    def build():
        state_shape = (batch, heads, dim_k, dim_v)

        @T.prim_func
        def main(
            updates: T.Tensor((batch, chunks, heads, dim_k, dim_v), "float32"),
            gates: T.Tensor((batch, chunks, heads, dim_k), "float32"),
            initial: T.Tensor(state_shape if seeded else (1,), "float32"),
            history: T.Tensor((batch, chunks + 1, heads, dim_k, dim_v), "float32"),
            final: T.Tensor(state_shape, "float32"),
        ):
            with T.Kernel(batch * heads * state_tiles, threads=threads) as (tile,):
                item = tile // (heads * state_tiles)
                head = tile // state_tiles % heads
                key = tile % state_tiles * state_rows
                state = T.alloc_fragment((state_rows, dim_v), "float32")
                if seeded:
                    T.copy(initial[item, head, key : key + state_rows, :], state)
                else:
                    T.clear(state)
                for chunk in T.serial(chunks):
                    T.copy(state, history[item, chunk, head, key : key + state_rows, :])
                    for row, col in T.Parallel(state_rows, dim_v):
                        factor = T.exp2(gates[item, chunk, head, key + row] * LOG2E)
                        state[row, col] = (
                            state[row, col] * factor + updates[item, chunk, head, key + row, col]
                        )
                T.copy(state, final[item, head, key : key + state_rows, :])

        return main

    return build()


class _InferenceChunkKernel(MusaGLAChunkFwdKernel):
    """The inference walk stores only the chunk-entry states and the public FP32 final state."""

    def _walk_program(self, cfg, has_initial_state):
        return _inference_state_walk(
            self.batch,
            self.heads,
            self.seq_len // self.chunk_size,
            self.dim_k,
            self.dim_v,
            has_initial_state,
        )


class MusaGLAPrefillFwdKernel(Kernel, GLAFwdInterface):
    """Equal-length and packed prefill over the chunked forward."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    preferred_over = frozenset({"gla_dense_prefill_musa", "gla_varlen_prefill_musa"})

    @classmethod
    def refusal(cls, call):
        if call.seq_len <= 1:
            return "serves prefill; a single-row call is the decode kernel's"
        return head_count_refusal(call.heads) or GLAChunkFwdKernel.region_refusal(
            call.dim_k, call.dim_v, CHUNK
        )

    def __init__(self, call):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        budget = self.build_target.smem_budget // 3
        shared_bytes = GLAChunkFwdKernel._shared_bytes(
            CHUNK, call.dim_k, call.dim_v, call.dtype.itemsize
        )
        self.chunk_rows = CHUNK if shared_bytes <= budget else CHUNK // 2
        self._chunks = {}

    def _chunk(self, batch: int, seq_len: int) -> GLAChunkFwdKernel:
        key = (batch, seq_len)
        if key not in self._chunks:
            self._chunks[key] = _InferenceChunkKernel(
                GLAChunkCall(
                    batch=batch,
                    seq_len=seq_len,
                    heads=self.call.heads,
                    dim_k=self.call.dim_k,
                    dim_v=self.call.dim_v,
                    chunk_size=self.chunk_rows,
                    scale=self.call.scale,
                    dtype=self.call.dtype,
                    device=self.call.device,
                )
            )
        return self._chunks[key]

    def _sequence(self, q, k, v, g, initial_state):
        """One equal-length batch: what the chunked kernel returns, cut back to its own rows."""
        batch, rows, heads, dim_k = q.shape
        covered = -(-rows // self.chunk_rows) * self.chunk_rows
        if covered != rows:
            dim_v = v.shape[-1]
            inputs = q, k, v, g
            pad = _pad_inputs(
                batch, rows, covered, heads, dim_k, dim_v, str(q.dtype).split(".")[-1]
            )
            q, k, v, g = (
                tensor.view(batch, covered, heads, original.shape[-1])
                for tensor, original in zip(
                    pad(*(original.view(batch, rows, -1) for original in inputs)),
                    inputs,
                    strict=True,
                )
            )
        output, final, _ = self._chunk(batch, covered)(q, k, v, g, initial_state)
        return output[:, :rows], final

    def forward(self, q, k, v, g, initial_state=None, cu_seqlens=None, cu_seqlens_cpu=None):
        if cu_seqlens is None:
            return self._sequence(q, k, v, g, initial_state)
        starts = (cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu).tolist()
        sequences = len(starts) - 1
        output = q.new_empty((q.shape[0], q.shape[1], q.shape[2], v.shape[3]))
        final = torch.empty(
            (sequences, self.call.heads, self.call.dim_k, self.call.dim_v),
            dtype=torch.float32,
            device=q.device,
        )
        for index in range(sequences):
            start, end = starts[index], starts[index + 1]
            state = None if initial_state is None else initial_state[index : index + 1]
            piece, piece_final = self._sequence(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                g[:, start:end],
                state,
            )
            output[:, start:end] = piece
            final[index] = piece_final[0]
        return output, final
