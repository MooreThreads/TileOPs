"""MUSA prelu kernels."""

from tileops.musa.kernels.elementwise._base import MusaKernel
from tileops.musa.kernels.elementwise.prelu_native import (
    PReLUFwdKernel as _PReLUFwdKernel,
)


class PReLUFwdKernel(MusaKernel, _PReLUFwdKernel):
    pass
