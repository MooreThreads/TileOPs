"""MUSA nan_to_num kernels."""

from tileops._kernels.elementwise.nan_to_num import (
    NanToNumFwdKernel as _NanToNumFwdKernel,
)
from tileops.musa.kernels.elementwise._base import MusaKernel


class NanToNumFwdKernel(MusaKernel, _NanToNumFwdKernel):
    pass
