"""MUSA arithmetic kernels."""

import tilelang.language as T
import tvm.tirx as tirx

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.elementwise._division import half_quotient
from tileops._kernels.elementwise._nan import bound, nan_max, nan_min
from tileops._kernels.elementwise.arithmetic import (
    _FAST_QUOTIENT,
    _first_holding,
    _on_float32,
)
from tileops._kernels.elementwise.arithmetic import (
    AddFwdKernel as _AddFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    DivFwdKernel as _DivFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    DivTruncFwdKernel as _DivTruncFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    FloorDivideFwdKernel as _FloorDivideFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    LerpFwdKernel as _LerpFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    LerpTensorFwdKernel as _LerpTensorFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    MaximumFwdKernel as _MaximumFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    MinimumFwdKernel as _MinimumFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    MulFwdKernel as _MulFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    PowFwdKernel as _PowFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    RemainderFwdKernel as _RemainderFwdKernel,
)
from tileops._kernels.elementwise.arithmetic import (
    SubFwdKernel as _SubFwdKernel,
)
from tileops.musa.kernels.elementwise._base import MusaKernel
from tileops.musa.kernels.elementwise._division import float32_quotient
from tileops.musa.kernels.elementwise._quotient import floored_tiers
from tileops.musa.kernels.elementwise.div import div_fp16_ragged, has_vector_tail


def _floor_divide_exact(num, den, dtype):
    zero = T.cast(0.0, "float32")
    one = T.cast(1.0, "float32")
    signed_zero = T.copysign(zero, num) * T.copysign(one, den)

    def rounded(div):
        def bump(floored):
            up = T.Cast("float32", T.Cast(dtype, floored + one))
            return tirx.Select(div - floored > T.cast(0.5, "float32"), up, floored)

        near = bound(T.Cast("float32", T.Cast(dtype, T.floor(div))), bump)
        return tirx.Select(div != zero, near, signed_zero)

    def slow():
        def from_mod(mod):
            flip = T.And(mod != zero, (den < zero) != (mod < zero))
            div = T.ieee_fdiv(num - mod, den)
            return bound(tirx.Select(flip, div - one, div), rounded)

        general = bound(T.fmod(num, den), from_mod)
        return T.if_then_else(den == zero, T.ieee_fdiv(num, den), general)

    def whole(k, q):
        return T.copysign(k, q)

    limit = {"float16": float(1 << 13), "bfloat16": float(1 << 16)}.get(str(dtype), _FAST_QUOTIENT)
    # The shared tiers try an approximate reciprocal before the IEEE quotient; a select
    # naming it compiles to a branch, so only the tier whose guard holds runs.
    return floored_tiers(num, den, dtype, limit, whole), slow()


def _remainder_exact(num, den, dtype):
    zero = T.cast(0.0, "float32")

    def from_quotient(k, q):
        r = T.ieee_fmaf(-k, den, num)
        return tirx.Select(r == zero, T.copysign(zero, num), r)

    def signed(mod):
        flip = T.And(mod != zero, (den < zero) != (mod < zero))
        return tirx.Select(flip, mod + den, mod)

    return floored_tiers(num, den, dtype, _FAST_QUOTIENT, from_quotient), bound(
        T.fmod(num, den), signed
    )


class AddFwdKernel(MusaKernel, _AddFwdKernel):
    pass


class DivFwdKernel(MusaKernel, _DivFwdKernel):
    @property
    def default_config(self):
        config = super().default_config
        threads, elements = 256, 2
        if (
            self.dtype_str == "float32"
            and self.strategy == "register_copy"
            and self.N_total >= 4 * elements * self._resident_threads()
            and self.N_total % (threads * elements) == 0
        ):
            config.update(threads=threads, num_per_thread=elements)
        return config

    @staticmethod
    def op_func(a, b):
        num, den = T.Cast("float32", a), T.Cast("float32", b)
        if a.dtype == "float32":
            return T.ieee_fdiv(num, den)
        if a.dtype == "float16":
            # Correct approximation error before rounding a subnormal FP16 tie.
            return T.Cast(a.dtype, half_quotient(num, den))
        return T.Cast(a.dtype, float32_quotient(str(a.dtype), num, den))

    @property
    def fast_func(self):
        return super().fast_func if self.dtype_str in {"bfloat16", "float32"} else None

    def _compile_ragged(self, cfg):
        return div_fp16_ragged(self.N_total, self.op_func)

    def forward(self, a, b):
        if (
            self.dtype_str == "float16"
            and self.a_shape == self.b_shape
            and has_vector_tail(self.N_total)
            and a.is_contiguous()
            and b.is_contiguous()
            and a.data_ptr() % VECTOR_ACCESS_BYTES == 0
            and b.data_ptr() % VECTOR_ACCESS_BYTES == 0
            and self.config == self.default_config
        ):
            self._require_devices(a=a, b=b)
            result = self.program(self._compile_ragged)(a.reshape(-1), b.reshape(-1))
            return result.reshape(self.result_shape)
        return super().forward(a, b)


class DivTruncFwdKernel(MusaKernel, _DivTruncFwdKernel):
    @staticmethod
    def op_func(a, b):
        num, den = T.Cast("float32", a), T.Cast("float32", b)
        return T.Cast(a.dtype, T.trunc(T.ieee_fdiv(num, den)))

    fast_func = None


class FloorDivideFwdKernel(MusaKernel, _FloorDivideFwdKernel):
    @staticmethod
    def op_func(a, b):
        def body(num, den):
            tiers, slow = _floor_divide_exact(num, den, a.dtype)
            return T.Cast(a.dtype, _first_holding(tiers, slow))

        return _on_float32(a, b, body)

    @staticmethod
    def fast_func(a, b):
        """The cheapest tier of ``op_func``, and where it holds; see ``GuardedOpFunc``.

        The tiers below it put MUSA's software divide and ``fmod`` behind a branch in
        every element. On bfloat16 that costs five times the row even where it never
        runs -- an 8M-element row is 351 us with the IEEE tier compiled in against 64 us
        without it -- and the linear-bias rows, which reuse one bias vector across four,
        spend most of their time in the register pressure it adds.
        """
        num, den = T.Cast("float32", a), T.Cast("float32", b)
        value, holds = _floor_divide_exact(num, den, a.dtype)[0][0]
        return T.Cast(a.dtype, value), holds


class LerpFwdKernel(MusaKernel, _LerpFwdKernel):
    pass


class LerpTensorFwdKernel(MusaKernel, _LerpTensorFwdKernel):
    pass


def _extreme_keep_left_zero(lhs, rhs, extreme):
    dtype = str(lhs.dtype)
    if not dtype.startswith(("float", "bfloat")):
        return extreme(lhs, rhs)
    bits_dtype, magnitude = ("uint32", 0x7FFFFFFF) if dtype == "float32" else ("uint16", 0x7FFF)
    bits = T.reinterpret(lhs, bits_dtype) | T.reinterpret(rhs, bits_dtype)
    zeros = (bits & T.cast(magnitude, bits_dtype)) == 0
    return tirx.Select(zeros, lhs, extreme(lhs, rhs))


class MaximumFwdKernel(MusaKernel, _MaximumFwdKernel):
    @staticmethod
    def op_func(a, b):
        if str(a.dtype) == "bfloat16":
            lhs, rhs = T.Cast("float32", a), T.Cast("float32", b)
            canonical_nan = T.reinterpret(a.dtype, T.uint16(0x7FFF))
            maximum = tirx.Select(lhs < rhs, b, a)
            return tirx.Select(T.Or(T.isnan(lhs), T.isnan(rhs)), canonical_nan, maximum)
        return _extreme_keep_left_zero(a, b, nan_max)


class MinimumFwdKernel(MusaKernel, _MinimumFwdKernel):
    @staticmethod
    def op_func(a, b):
        return _extreme_keep_left_zero(a, b, nan_min)


class MulFwdKernel(MusaKernel, _MulFwdKernel):
    pass


class PowFwdKernel(MusaKernel, _PowFwdKernel):
    @property
    def _stage_row_exponent(self):
        return (
            self.dtype_str in {"float16", "bfloat16"}
            and self.a_numel == self.N_total
            and self.b_numel == self.row_broadcast_inner
        )

    @property
    def stage_broadcast(self):
        return self._stage_row_exponent or super().stage_broadcast

    @property
    def bias_rows(self):
        return None if self._stage_row_exponent else super().bias_rows


class RemainderFwdKernel(MusaKernel, _RemainderFwdKernel):
    @staticmethod
    def op_func(a, b):
        def body(num, den):
            tiers, slow = _remainder_exact(num, den, a.dtype)
            return T.Cast(a.dtype, _first_holding(tiers, slow))

        return _on_float32(a, b, body)

    @staticmethod
    def fast_func(a, b):
        """The cheapest tier of ``op_func``, and where it holds; see ``GuardedOpFunc``."""
        num, den = T.Cast("float32", a), T.Cast("float32", b)
        value, holds = _remainder_exact(num, den, a.dtype)[0][0]
        return T.Cast(a.dtype, value), holds


class SubFwdKernel(MusaKernel, _SubFwdKernel):
    pass
