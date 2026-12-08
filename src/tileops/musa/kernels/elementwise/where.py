"""MUSA where kernels."""

from tileops._kernels.elementwise.where import (
    WhereFwdKernel as _WhereFwdKernel,
)
from tileops.musa.kernels.elementwise._base import MusaKernel


class WhereFwdKernel(MusaKernel, _WhereFwdKernel):
    pass
