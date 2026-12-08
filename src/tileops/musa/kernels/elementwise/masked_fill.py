"""MUSA masked_fill kernels."""

from tileops._kernels.elementwise.masked_fill import (
    MaskedFillFwdKernel as _MaskedFillFwdKernel,
)
from tileops._kernels.elementwise.masked_fill import (
    MaskedFillTensorValueFwdKernel as _MaskedFillTensorValueFwdKernel,
)
from tileops.musa.kernels.elementwise._base import MusaKernel


class MaskedFillFwdKernel(MusaKernel, _MaskedFillFwdKernel):
    pass


class MaskedFillTensorValueFwdKernel(MusaKernel, _MaskedFillTensorValueFwdKernel):
    pass
