"""MUSA bitwise kernels."""

from tileops._kernels.elementwise.bitwise import (
    BitwiseAndBoolStorageFwdKernel as _BitwiseAndBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.bitwise import (
    BitwiseAndFwdKernel as _BitwiseAndFwdKernel,
)
from tileops._kernels.elementwise.bitwise import (
    BitwiseNotFwdKernel as _BitwiseNotFwdKernel,
)
from tileops._kernels.elementwise.bitwise import (
    BitwiseOrBoolStorageFwdKernel as _BitwiseOrBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.bitwise import (
    BitwiseOrFwdKernel as _BitwiseOrFwdKernel,
)
from tileops._kernels.elementwise.bitwise import (
    BitwiseXorBoolStorageFwdKernel as _BitwiseXorBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.bitwise import (
    BitwiseXorFwdKernel as _BitwiseXorFwdKernel,
)
from tileops.musa.kernels.elementwise._base import MusaKernel


class BitwiseAndBoolStorageFwdKernel(MusaKernel, _BitwiseAndBoolStorageFwdKernel):
    preferred_over = frozenset({"bitwise_and_musa"})


class BitwiseAndFwdKernel(MusaKernel, _BitwiseAndFwdKernel):
    pass


class BitwiseNotFwdKernel(MusaKernel, _BitwiseNotFwdKernel):
    pass


class BitwiseOrBoolStorageFwdKernel(MusaKernel, _BitwiseOrBoolStorageFwdKernel):
    preferred_over = frozenset({"bitwise_or_musa"})


class BitwiseOrFwdKernel(MusaKernel, _BitwiseOrFwdKernel):
    pass


class BitwiseXorBoolStorageFwdKernel(MusaKernel, _BitwiseXorBoolStorageFwdKernel):
    preferred_over = frozenset({"bitwise_xor_musa"})


class BitwiseXorFwdKernel(MusaKernel, _BitwiseXorFwdKernel):
    pass
