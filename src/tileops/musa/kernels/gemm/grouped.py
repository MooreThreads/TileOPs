"""Grouped GEMM on MUSA."""

import torch

from tileops._kernels.gemm.grouped.general import GroupedGEMMKernel
from tileops.backend._dispatch import device_facts_of
from tileops.musa.kernels.gemm.grouped_dgrad import grouped_dgrad
from tileops.musa.kernels.gemm.grouped_tme import grouped_nt
from tileops.musa.kernels.gemm.grouped_wgrad import grouped_wgrad

__all__ = ["MusaGroupedGEMMKernel"]


class MusaGroupedGEMMKernel(GroupedGEMMKernel):
    """Aligned TME schedules with a masked fallback for other grouped GEMMs."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    # The in-tree tiles are tuned for SM90. On MUSA the weight-gradient layout
    # (transpose_a) is bound by the block shape rather than the MMA: 32x128x128 runs
    # 7.7 ms on moe-wgrad and 64x128x64/3/512 1.76 ms. The fwd/dgrad layout wants a
    # narrower N tile too, 2.25 -> 2.00 ms, while keeping N wide enough for its N tail.
    _DEFAULT_CONFIGS = {
        (True, False): {
            "block_m": 64,
            "block_n": 128,
            "block_k": 64,
            "num_stages": 3,
            "threads": 512,
        },
        (False, True): {
            "block_m": 64,
            "block_n": 128,
            "block_k": 64,
            "num_stages": 3,
            "threads": 512,
        },
        # The NN layout is the weight-gradient one: each group's B is read once per M tile,
        # so a wide 256x256 tile that spans a whole group cuts that traffic fourfold
        # (moe-dgrad: 1.63 ms -> 1.39).
        (False, False): {
            "block_m": 256,
            "block_n": 256,
            "block_k": 32,
            "num_stages": 4,
            "threads": 512,
        },
    }

    @property
    def default_config(self) -> dict:
        layout = (self.transpose_a, self.transpose_b)
        if layout in self._DEFAULT_CONFIGS:
            return self._DEFAULT_CONFIGS[layout]
        return super().default_config

    def request_tune(self) -> None:
        return None

    def _compile(self, cfg):
        if (
            cfg == self.default_config
            and not self.transpose_a
            and self.transpose_b
            and self.dtype_str in ("float16", "bfloat16")
            and self.batch_sum <= 16
            and self.N % 128 == 0
            and self.K % 64 == 0
        ):
            return grouped_nt.compile(
                self.batch_sum,
                self.batch_count,
                self.N,
                self.K,
                self.dtype_str,
                16,
                128,
                64,
                2,
                128,
                weight_cache="cache_none",
            )
        if (
            cfg == self.default_config
            and not self.transpose_a
            and self.transpose_b
            and self.dtype_str in ("float16", "bfloat16")
            and self.batch_sum >= 64
            and self.N % 256 == 0
            and self.K % 64 == 0
        ):
            wide_rows = self.N > 2048 or self.batch_sum >= self.batch_count * 256
            block_m, threads = (256, 512) if wide_rows else (64, 256)
            stages = 2
            weight_cache = "cache_none" if self.batch_sum <= self.batch_count * block_m else None
            if (
                not wide_rows
                and weight_cache is not None
                and self.batch_sum * 2 >= self.batch_count * block_m
                and self.K >= 16 * 64
                and device_facts_of(torch.device("musa", self.device_index)).arch == 31
            ):
                stages, threads = 3, 128
            return grouped_nt.compile(
                self.batch_sum,
                self.batch_count,
                self.N,
                self.K,
                self.dtype_str,
                block_m,
                256,
                64,
                stages,
                threads,
                weight_cache=weight_cache,
            )
        if (
            not self.transpose_b
            and self.dtype_str == "float16"
            and cfg == self.default_config
            and self.N % 8 == 0
            and self.K % 8 == 0
        ):
            dimensions = self.batch_count, self.batch_sum, self.N, self.K
            if not self.transpose_a:
                return grouped_dgrad.compile(*dimensions)
            if device_facts_of(torch.device("musa", self.device_index)).arch == 31:
                return grouped_wgrad.compile(*dimensions)
        return super()._compile(cfg)
