"""MUSA SiLU with two register vectors on sufficiently large 16-bit grids."""

import torch

from tileops._kernels.elementwise._policy import TARGET_BLOCKS
from tileops.musa.kernels.elementwise.activations import SiLUFwdKernel as _SiLUFwdKernel


class SiLUFwdKernel(_SiLUFwdKernel):
    @property
    def default_config(self):
        config = super().default_config
        if self.dtype in (torch.float16, torch.bfloat16):
            vector = self.BYTES_PER_THREAD // self.dtype.itemsize
            tile = config["threads"] * (2 * vector)
            if (
                config["num_per_thread"] == vector
                and self.N_total % tile == 0
                and self.N_total // tile >= TARGET_BLOCKS
            ):
                config["num_per_thread"] = 2 * vector
        return config
