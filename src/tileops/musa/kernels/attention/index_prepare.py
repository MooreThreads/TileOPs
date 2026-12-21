"""MUSA schedules for the unquantized block indexer."""

from dataclasses import replace

import torch

from tileops._kernels.attention.block_index_prepare import BlockIndexPrepareKernel
from tileops._kernels.attention.relu_index_scores import ReLUIndexScoresKernel


class _MusaIndexer:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = replace(self.kernel, target="musa")


class MusaBlockIndexPrepareKernel(_MusaIndexer, BlockIndexPrepareKernel):
    @property
    def autotune_supply_prog(self):
        def supply(params):
            device = torch.device("musa", self.device_index)

            def random(shape):
                return torch.randn(shape, dtype=torch.bfloat16, device=device)

            return [
                random((1, self.heads, 128)),
                random((1, 128)),
                random((128,)),
                random((128,)),
                torch.full((1,), 511, dtype=torch.int64, device=device),
                torch.randn((512, self.rotary_dim), dtype=self.table_dtype, device=device),
                random((1, 4, 128)),
                random((1, 128, 128)),
            ]

        return supply


class MusaReLUIndexScoresKernel(_MusaIndexer, ReLUIndexScoresKernel):
    @property
    def autotune_supply_prog(self):
        def supply(params):
            device = torch.device("musa", self.device_index)
            return [
                torch.randn((1, 1, self.heads, self.dim), dtype=torch.bfloat16, device=device),
                torch.randn((1, 1032, self.dim), dtype=torch.bfloat16, device=device),
                torch.zeros((1, 1), dtype=torch.int32, device=device),
                torch.full((1, 1), 1032, dtype=torch.int32, device=device),
            ]

        return supply
