"""MUSA logical kernels."""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.elementwise._broadcast import row_major_strides
from tileops._kernels.elementwise.logical import (
    LogicalAndBoolStorageFwdKernel as _LogicalAndBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.logical import (
    LogicalAndFwdKernel as _LogicalAndFwdKernel,
)
from tileops._kernels.elementwise.logical import (
    LogicalNotBoolStorageFwdKernel as _LogicalNotBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.logical import (
    LogicalNotFwdKernel as _LogicalNotFwdKernel,
)
from tileops._kernels.elementwise.logical import (
    LogicalOrBoolStorageFwdKernel as _LogicalOrBoolStorageFwdKernel,
)
from tileops._kernels.elementwise.logical import (
    LogicalOrFwdKernel as _LogicalOrFwdKernel,
)
from tileops._kernels.kernel_base import CompiledProgram
from tileops.musa.kernels.elementwise._base import MusaKernel

_THREADS = 128
_VECTOR = 8


def _truthy(value):
    dtype = str(value.dtype)
    if dtype in ("float16", "bfloat16"):
        return (T.reinterpret(value, "uint16") & T.uint16(0x7FFF)) != T.uint16(0)
    if dtype == "float32":
        return (T.reinterpret(value, "uint32") & T.uint32(0x7FFFFFFF)) != T.uint32(0)
    return value != T.cast(0, value.dtype)


@tilelang.jit(out_idx=[2], target="musa")
def _periodic_logical(size, period, row_width, dtype, is_or, threads):
    tile = threads * _VECTOR

    @T.prim_func
    def periodic_logical(
        dense: T.Tensor((size,), dtype),
        bias: T.Tensor((period,), dtype),
        output: T.Tensor((size,), "int8"),
    ):
        with T.Kernel(size // tile, threads=threads) as block:
            offset = block * tile + T.get_thread_binding() * _VECTOR
            flag = T.alloc_var("bool", _truthy(bias[offset // row_width % period]))
            values = T.alloc_local((_VECTOR,), dtype)
            result = T.alloc_local((_VECTOR,), "int8")
            for item in T.vectorized(_VECTOR):
                values[item] = dense[offset + item]
            for item in T.unroll(_VECTOR):
                if is_or:
                    result[item] = T.cast(_truthy(values[item]) | flag, "int8")
                else:
                    result[item] = T.cast(_truthy(values[item]) & flag, "int8")
            for item in T.vectorized(_VECTOR):
                output[offset + item] = result[item]

    return periodic_logical


class _MusaLogicalKernel(MusaKernel):
    CSRC_HEADERS = ()
    lane_mask_func = None
    _is_or = False

    def _periodic_layout(self):
        shape = self.coalesced_shape
        if (
            self.dtype_str not in ("float16", "bfloat16", "float32")
            or not self._bool_via_int8
            or len(shape) < 2
            or shape[-1] % _VECTOR
            or not 0 < self.N_total < 2**31
        ):
            return None
        dense = tuple(row_major_strides(shape))
        bias = (0,) * (len(shape) - 2) + (1, 0)
        if (self.a_strides, self.b_strides) == (dense, bias):
            return False
        if (self.a_strides, self.b_strides) == (bias, dense):
            return True
        return None

    def _covers_grid(self, threads):
        tile = threads * _VECTOR
        return (
            threads in (_THREADS, 2 * _THREADS)
            and self.N_total % tile == 0
            and self.N_total // tile >= self.build_target.sm_count
        )

    @property
    def default_config(self):
        config = super().default_config
        if self._periodic_layout() is not None and self._covers_grid(_THREADS):
            config.update(threads=_THREADS, num_per_thread=_VECTOR)
        return config

    def _compile_periodic(self, _config, threads):
        period, row_width = self.coalesced_shape[-2:]
        return CompiledProgram(
            _periodic_logical(self.N_total, period, row_width, self.dtype_str, self._is_or, threads)
        )

    def _compile_periodic_fallback(self, config):
        return self.kernel(config["threads"], 1)

    def _compile(self, config):
        reverse = self._periodic_layout()
        threads = config["threads"]
        if reverse is None or config["num_per_thread"] != _VECTOR or not self._covers_grid(threads):
            return super()._compile(config)

        def launch(left, right):
            dense, bias = (right, left) if reverse else (left, right)
            if dense.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(self._compile_periodic_fallback)(left, right)
            return self.program(self._compile_periodic, threads)(dense, bias)

        return launch


class LogicalAndBoolStorageFwdKernel(MusaKernel, _LogicalAndBoolStorageFwdKernel):
    preferred_over = frozenset({"logical_and_musa"})


class LogicalAndFwdKernel(_MusaLogicalKernel, _LogicalAndFwdKernel):
    @staticmethod
    def op_func(lhs, rhs):
        return _truthy(lhs) & _truthy(rhs)


class LogicalNotBoolStorageFwdKernel(MusaKernel, _LogicalNotBoolStorageFwdKernel):
    preferred_over = frozenset({"logical_not_musa"})


class LogicalNotFwdKernel(MusaKernel, _LogicalNotFwdKernel):
    pass


class LogicalOrBoolStorageFwdKernel(MusaKernel, _LogicalOrBoolStorageFwdKernel):
    preferred_over = frozenset({"logical_or_musa"})


class LogicalOrFwdKernel(_MusaLogicalKernel, _LogicalOrFwdKernel):
    _is_or = True

    @staticmethod
    def op_func(lhs, rhs):
        return _truthy(lhs) | _truthy(rhs)
