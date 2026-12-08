from dataclasses import replace

import torch

from tileops._kernels.autotune import TUNING_FATAL
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.linear_attention.deltanet.chunk_bwd import (
    DeltaNetChunkBwdKernel as _DeltaNetChunkBwdKernel,
)
from tileops._kernels.linear_attention.deltanet.chunk_bwd import walk_threads, walk_tl
from tileops.musa.kernels.linear_attention.deltanet_chunk_bwd_parallel import _bwd_parallel_tl
from tileops.musa.kernels.linear_attention.deltanet_chunk_bwd_walk import dh_walk_tl
from tileops.musa.kernels.linear_attention.deltanet_compute_w_u_bwd import compute_w_u_bwd_tl


class DeltaNetChunkBwdKernel(_DeltaNetChunkBwdKernel):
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
        block_v = cfg["block_v"]
        stages = cfg["num_stages"]
        interior_chunks = self.seq_len // self.chunk_size - 2
        if interior_chunks <= stages:
            walk = dh_walk_tl(*args)
        else:
            walk = replace(
                walk_tl(*args, backward=True), target="musa", compile_flags=["-O3", "-DENABLE_BF16"]
            )
        return (
            CompiledProgram(_bwd_parallel_tl(*args)(cfg["parallel_threads"])),
            CompiledProgram(walk(block_v, stages, walk_threads(block_v, self.dim_k, self.wgmma))),
            CompiledProgram(compute_w_u_bwd_tl(*args)(cfg["threads"])),
        )

    def autotune(self, warmup=10, rep=10):
        from tilelang.profiler import do_bench

        device = torch.device("musa", self.device_index)
        dtype = getattr(torch, self.dtype_str)
        key_shape = (self.batch, self.head, self.seq_len, self.dim_k)
        value_shape = (self.batch, self.head, self.seq_len, self.dim_v)
        q = torch.randn(key_shape, device=device, dtype=dtype)
        k, w = torch.randn_like(q), torch.randn_like(q)
        do = torch.randn(value_shape, device=device, dtype=dtype)
        v, u = torch.randn_like(do), torch.randn_like(do)
        beta = torch.rand((self.batch, self.head, self.seq_len), device=device, dtype=dtype)
        states = torch.randn(
            (self.batch, self.head, self.seq_len // self.chunk_size + 1, self.dim_k, self.dim_v),
            device=device,
            dtype=torch.float32,
        )
        aw = torch.randn(
            (self.batch, self.head, self.seq_len, self.chunk_size), device=device, dtype=dtype
        )
        au = torch.randn_like(aw)
        base = self.default_config
        configs = [dict(base, parallel_threads=threads, threads=threads) for threads in (128, 256)]
        best_time, best_config = float("inf"), None
        for config in self.tuning_candidates(configs):
            try:
                self._publish(config, self._programs)
                elapsed = do_bench(
                    lambda: self.forward(do, q, k, v, beta, states, aw, au, w, u),
                    warmup=warmup,
                    rep=rep,
                )
                if elapsed < best_time:
                    best_time, best_config = elapsed, config
            except TUNING_FATAL:
                raise
            except Exception:
                continue
        if best_config is None:
            raise RuntimeError("No valid MUSA DeltaNet chunk backward autotune configuration")
        self._publish(best_config, self._programs)
