from dataclasses import replace

import torch
from torch.nn import functional as F

from tileops._kernels.autotune import TUNING_FATAL
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops._kernels.linear_attention.deltanet.chunk_fwd import (
    DeltaNetChunkFwdKernel as _DeltaNetChunkFwdKernel,
)
from tileops._kernels.linear_attention.deltanet.chunk_fwd import _h_recurrence_tl
from tileops.musa.kernels.linear_attention.deltanet.chunk_fwd import _output_o_tl
from tileops.musa.kernels.linear_attention.deltanet.fused_prepare_compute_w_u import (
    fused_prepare_compute_w_u_musa_tl,
)
from tileops.musa.kernels.linear_attention.deltanet_chunk_prepare import prepare
from tileops.musa.kernels.linear_attention.deltanet_chunk_prepare_fast import (
    prefer_head_major_prepare,
)
from tileops.musa.kernels.linear_attention.deltanet_chunk_prepare_fused import (
    SOLVE_TILE,
    fused_block_prepare,
)


class DeltaNetChunkFwdKernel(_DeltaNetChunkFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def entry_for(cls, call):
        arguments = (
            call.batch,
            call.heads,
            call.seq_len,
            call.chunk_size,
            call.dim_k,
            call.dim_v,
            cls.dtype_to_str(call.dtype),
        )
        index = call.device.index if call.device is not None else None
        return (*arguments, index), lambda: cls(*arguments, device_index=index)

    def __init__(self, batch, head, seq_len, chunk_size, dim_k, dim_v, dtype, *, device_index=None):
        Kernel.__init__(self, device_index=device_index)
        self.batch, self.head, self.seq_len = batch, head, seq_len
        self.chunk_size, self.dim_k = chunk_size, dim_k
        self.value_width = dim_v
        self.dim_v = 1 << (dim_v - 1).bit_length()
        self.dtype = dtype
        self._walk = False
        self.init_config()

    @property
    def default_config(self):
        # 256 threads is 1.5x faster (train-2k: 2.48 ms -> 1.60 ms) but wrong for a chunk of
        # 32 across two heads (the backward's tolerance fails there), so a chunk that wide
        # keeps the narrow block; 512 is wrong everywhere.
        return {"threads": 256 if self.chunk_size >= 64 and self.head >= 4 else 128}

    def _programs(self, cfg):
        args = (
            self.batch,
            self.head,
            self.seq_len,
            self.chunk_size,
            self.dim_k,
            self.dim_v,
            self.dtype_str,
        )
        threads = cfg["threads"]
        head_major = False
        state_threads = threads
        block_v = min(64, self.dim_v) if self.chunk_size >= 128 else 0
        if (
            self.chunk_size == SOLVE_TILE
            and self.dim_k % SOLVE_TILE == 0
            and self.dim_v % SOLVE_TILE == 0
            and self.dtype in ("float16", "bfloat16")
        ):
            head_major = prefer_head_major_prepare(
                self.batch,
                self.head,
                self.seq_len,
                self.dim_k,
                self.dim_v,
                self.build_target.sm_count,
            )
            fused = fused_block_prepare(
                self.batch, self.head, self.seq_len, self.dim_k, self.dim_v, self.dtype_str
            )
            sequences = self.batch * self.head
            value_tile = SOLVE_TILE // 2
            if self.dim_v > SOLVE_TILE and sequences < self.build_target.sm_count:
                block_v = value_tile
                state_threads = 128
        elif self.chunk_size >= 128:
            fused = prepare(*args)(threads)
        else:
            fused = fused_prepare_compute_w_u_musa_tl(*args)(1, threads)
        state = replace(
            _h_recurrence_tl(*args, block_v=block_v),
            target="musa",
            compile_flags=["-O3", "-DENABLE_BF16"],
        )(1, state_threads)
        output = _output_o_tl(
            *args,
            late_loads=self.chunk_size >= 128,
            from_walk=False,
            use_tma=head_major and self.dtype_str == "bfloat16",
        )(threads)
        return CompiledProgram(fused), CompiledProgram(state), CompiledProgram(output)

    def forward(self, q, k, v, beta):
        """Use a descriptor-aligned value width without changing the logical outputs."""
        pad = self.dim_v - self.value_width
        if not pad:
            return super().forward(q, k, v, beta)
        out, states, aw, au, w, u = super().forward(q, k, F.pad(v, (0, pad)), beta)
        width = self.value_width
        return out[..., :width], states[..., :width], aw, au, w, u[..., :width]

    def autotune(self, warmup=10, rep=10):
        from tilelang.profiler import do_bench

        device = torch.device("musa", self.device_index)
        dtype = getattr(torch, self.dtype_str)
        q = torch.randn(
            (self.batch, self.head, self.seq_len, self.dim_k), device=device, dtype=dtype
        )
        k = torch.randn_like(q)
        v = torch.randn(
            (self.batch, self.head, self.seq_len, self.dim_v), device=device, dtype=dtype
        )
        beta = torch.rand((self.batch, self.head, self.seq_len), device=device, dtype=dtype)
        best_time, best_config = float("inf"), None
        for config in self.tuning_candidates([{"threads": 128}, {"threads": 256}]):
            try:
                fused, state, output = self._programs(config)

                def run(fused=fused, state=state, output=output):
                    _, _, w, u = fused(k, v, beta)
                    states, v_new = state(k, w, u)
                    return output(q, k, states, v_new)

                elapsed = do_bench(run, warmup=warmup, rep=rep)
                if elapsed < best_time:
                    best_time, best_config = elapsed, config
            except TUNING_FATAL:
                raise
            except Exception:
                continue
        if best_config is None:
            raise RuntimeError("No valid MUSA DeltaNet chunk forward autotune configuration")
        self._publish(best_config, self._programs)
