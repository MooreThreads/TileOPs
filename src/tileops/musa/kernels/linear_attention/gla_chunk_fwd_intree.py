"""GLA chunked forward on MUSA: the in-tree chunk kernel, unchanged.

The scalar per-timestep loop it replaces walked the sequence one token at a time with 32
threads: 2k tokens cost 32.6 ms against 0.10 ms here, which runs the chunk-local update,
the state walk and the output pass as three tiled launches.
"""

import warnings

import torch

from tileops._kernels.autotune import TUNING_FATAL
from tileops._kernels.linear_attention.gla.chunk_fwd import (
    GLAChunkFwdKernel as _GLAChunkFwdKernel,
)
from tileops._utils.cupti import attributed_samples, l2_flush_buffer, median_busy_ms
from tileops._utils.mupti import collect_musa_mupti_repeats


class MusaGLAChunkFwdKernel(_GLAChunkFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    preferred_over = frozenset({"gla_chunk_fwd_musa"})

    def autotune(self, warmup: int = 10, rep: int = 10) -> None:
        dims = (self.batch, self.seq_len, self.heads)
        device = self._build_device
        options = {"device": device, "dtype": getattr(torch, self.dtype_name)}
        query = torch.randn(*dims, self.dim_k, **options) * 0.1
        key = torch.randn(*dims, self.dim_k, **options) * 0.1
        value = torch.randn(*dims, self.dim_v, **options) * 0.1
        gate = -torch.rand(*dims, self.dim_k, **options)
        state = torch.zeros(
            self.batch, self.heads, self.dim_k, self.dim_v, device=device, dtype=torch.float32
        )
        flush = l2_flush_buffer(device)

        def prepare(_iteration):
            flush.max()
            torch.musa.synchronize(device)

        def launch(_iteration):
            self.forward(query, key, value, gate, state)

        best_time, best_config = float("inf"), None
        for config in self.tuning_candidates(self.autotune_configs):
            try:
                with self._trying(config), torch.musa.device(device):
                    for iteration in range(warmup):
                        prepare(iteration)
                        launch(iteration)
                    torch.musa.synchronize(device)
                    kernels, iterations, dropped = collect_musa_mupti_repeats(launch, rep, prepare)
                    elapsed = median_busy_ms(attributed_samples(kernels, iterations, rep, dropped))
            except TUNING_FATAL:
                raise
            except Exception as exc:
                warnings.warn(
                    f"Autotune config {config} failed: {exc}", RuntimeWarning, stacklevel=2
                )
                continue
            if elapsed < best_time:
                best_time, best_config = elapsed, config
        if best_config is None:
            warnings.warn(
                "Autotuning failed; the published config stays", RuntimeWarning, stacklevel=2
            )
            return
        self._publish(best_config, self._programs)
