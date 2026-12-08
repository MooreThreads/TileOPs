"""MUSA comparison kernels."""

import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.elementwise._broadcast import row_major_strides
from tileops._kernels.elementwise.comparison import (
    AlwaysFalseFwdKernel as _AlwaysFalseFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    AlwaysTrueFwdKernel as _AlwaysTrueFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    EqBoolStorageFwdKernel as _EqBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    EqFwdKernel as _EqFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    GeBoolStorageFwdKernel as _GeBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    GeFwdKernel as _GeFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    GtBoolStorageFwdKernel as _GtBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    GtFwdKernel as _GtFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    IsfiniteFwdKernel as _IsfiniteFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    IsinfFwdKernel as _IsinfFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    IsnanFwdKernel as _IsnanFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    LeBoolStorageFwdKernel as _LeBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    LeFwdKernel as _LeFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    LtBoolStorageFwdKernel as _LtBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    LtFwdKernel as _LtFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    NeBoolStorageFwdKernel as _NeBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.comparison import (
    NeFwdKernel as _NeFwdKernel,
)
from tileops._kernels.kernel_base import CompiledProgram
from tileops.musa.kernels.elementwise._base import MusaKernel
from tileops.musa.kernels.elementwise.ge import GE_VECTOR_WIDTH, periodic_row_compare


class _MusaCompareKernel(MusaKernel):
    CSRC_HEADERS = ()
    lane_mask_func = None


class AlwaysFalseFwdKernel(MusaKernel, _AlwaysFalseFwdKernel):
    pass


class AlwaysTrueFwdKernel(MusaKernel, _AlwaysTrueFwdKernel):
    pass


class EqBoolStorageFwdKernel(MusaKernel, _EqBoolStorageFwdKernel):
    preferred_over = frozenset({"eq_musa"})


class GeBoolStorageFwdKernel(MusaKernel, _GeBoolStorageFwdKernel):
    preferred_over = frozenset({"ge_musa"})


class _PeriodicRowCompareKernel(_MusaCompareKernel):
    _swap_row_operands = False
    _row_relation = "ge"

    def _periodic_row_layout(self):
        shape = self.coalesced_shape
        if (
            self.dtype_str not in ("float16", "bfloat16")
            or len(shape) < 2
            or shape[-1] % GE_VECTOR_WIDTH
            or self.N_total < self._resident_threads() * GE_VECTOR_WIDTH
        ):
            return None
        dense = tuple(row_major_strides(shape))
        bias = (0,) * (len(shape) - 2) + (1, 0)
        if (self.a_strides, self.b_strides) == (dense, bias):
            return False
        if (self.a_strides, self.b_strides) == (bias, dense):
            return True
        return None

    @property
    def default_config(self):
        config = super().default_config
        threads = 128
        if (
            self._periodic_row_layout() is not None
            and self.N_total % (threads * GE_VECTOR_WIDTH) == 0
        ):
            config.update(threads=threads, num_per_thread=GE_VECTOR_WIDTH)
        return config

    def _compile(self, cfg):
        threads = cfg["threads"]
        reverse = self._periodic_row_layout()
        if (
            reverse is None
            or cfg["num_per_thread"] != GE_VECTOR_WIDTH
            or self.N_total % (threads * GE_VECTOR_WIDTH)
        ):
            return super()._compile(cfg)
        period, row_width = self.coalesced_shape[-2:]
        swap = self._swap_row_operands
        vectorized = CompiledProgram(
            periodic_row_compare(
                self.N_total,
                period,
                row_width,
                self.dtype_str,
                threads,
                reverse ^ swap,
                relation=self._row_relation,
            )
        )

        def launch(left, right):
            dense = right if reverse else left
            if dense.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(self._compile_scalar_row)(left, right)
            return vectorized(right, left) if swap else vectorized(left, right)

        return launch

    def _compile_scalar_row(self, cfg):
        return self.kernel(cfg["threads"], 1)


class EqFwdKernel(_PeriodicRowCompareKernel, _EqFwdKernel):
    _row_relation = "eq"

    @property
    def default_config(self):
        config = super().default_config
        if (
            self.strategy == "register_copy"
            and self.dtype_str == "float16"
            and self.build_target.arch == 31
            and config["num_per_thread"] > GE_VECTOR_WIDTH
            and self.N_total >= self._resident_threads() * GE_VECTOR_WIDTH
            and self.N_total % (config["threads"] * GE_VECTOR_WIDTH) == 0
        ):
            config["num_per_thread"] = GE_VECTOR_WIDTH
        return config


class GeFwdKernel(_PeriodicRowCompareKernel, _GeFwdKernel):
    pass


class GtBoolStorageFwdKernel(MusaKernel, _GtBoolStorageFwdKernel):
    preferred_over = frozenset({"gt_musa"})


class GtFwdKernel(_PeriodicRowCompareKernel, _GtFwdKernel):
    _row_relation = "lt"
    _swap_row_operands = True

    @property
    def default_config(self):
        config = super().default_config
        if (
            self.strategy == "register_copy"
            and self.dtype_str == "float16"
            and config["num_per_thread"] > GE_VECTOR_WIDTH
            and self.N_total >= self._resident_threads() * GE_VECTOR_WIDTH
            and self.N_total % (config["threads"] * GE_VECTOR_WIDTH) == 0
        ):
            config["num_per_thread"] = GE_VECTOR_WIDTH
        return config


class IsfiniteFwdKernel(MusaKernel, _IsfiniteFwdKernel):
    pass


class IsinfFwdKernel(_MusaCompareKernel, _IsinfFwdKernel):
    @property
    def default_config(self):
        config = super().default_config
        items = 16 // self.output_dtype.itemsize
        tile = config["threads"] * items
        if (
            self.dtype_str == "float32"
            and self.N_total >= self._resident_threads() * items
            and self.N_total % tile == 0
        ):
            config["num_per_thread"] = items
        return config


class IsnanFwdKernel(MusaKernel, _IsnanFwdKernel):
    pass


class LeBoolStorageFwdKernel(MusaKernel, _LeBoolStorageFwdKernel):
    preferred_over = frozenset({"le_musa"})


class LeFwdKernel(_PeriodicRowCompareKernel, _LeFwdKernel):
    _swap_row_operands = True

    @property
    def default_config(self):
        config = super().default_config
        if (
            self.strategy == "register_copy"
            and self.dtype_str == "float16"
            and self.build_target.arch == 31
            and config["num_per_thread"] > GE_VECTOR_WIDTH
            and self.N_total >= self._resident_threads() * GE_VECTOR_WIDTH
            and self.N_total % (config["threads"] * GE_VECTOR_WIDTH) == 0
        ):
            config["num_per_thread"] = GE_VECTOR_WIDTH
        return config


class LtBoolStorageFwdKernel(MusaKernel, _LtBoolStorageFwdKernel):
    preferred_over = frozenset({"lt_musa"})


class LtFwdKernel(_PeriodicRowCompareKernel, _LtFwdKernel):
    _row_relation = "lt"


class NeBoolStorageFwdKernel(MusaKernel, _NeBoolStorageFwdKernel):
    preferred_over = frozenset({"ne_musa"})


class NeFwdKernel(_PeriodicRowCompareKernel, _NeFwdKernel):
    _row_relation = "ne"

    @property
    def default_config(self):
        config = super().default_config
        threads = 256
        if (
            self.strategy == "register_copy"
            and self.dtype_str == "float16"
            and config["num_per_thread"] > GE_VECTOR_WIDTH
            and self.N_total >= self._resident_threads() * GE_VECTOR_WIDTH
            and self.N_total % (threads * GE_VECTOR_WIDTH) == 0
        ):
            config.update(threads=threads, num_per_thread=GE_VECTOR_WIDTH)
        return config

    @staticmethod
    def op_func(left, right):
        if str(left.dtype) in ("float16", "bfloat16"):
            left, right = T.cast(left, "float32"), T.cast(right, "float32")
        return left != right
