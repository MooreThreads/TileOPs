"""MUSA alibi kernels."""

import torch

from tileops._kernels.elementwise.alibi import AlibiFwdKernel as _AlibiFwdKernel
from tileops.musa.kernels.elementwise._base import MusaKernel


class AlibiFwdKernel(MusaKernel, _AlibiFwdKernel):
    def forward(self):
        compiled = self.program(self._compile)
        if self.device_index is None:
            out = compiled()
        else:
            with torch.musa.device(self.device_index):
                out = compiled()
        return out.reshape(self.num_heads, self.seq_len, self.seq_len)
