"""MUSA unary math kernels."""

import math

import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.elementwise._base import UnaryKernel
from tileops._kernels.elementwise._dtype import FLOAT_DTYPES, INT_DTYPES
from tileops._kernels.elementwise._erf import _CLAMP, _POLY_COEFFS
from tileops._kernels.elementwise._nan import bound, keep_nan
from tileops._kernels.elementwise.call_spec import (
    RoundCall,
    RoundFwdInterface,
    UnaryElementwiseFwdInterface,
)
from tileops._kernels.elementwise.math_unary import (
    AbsFwdKernel as _AbsFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    CeilFwdKernel as _CeilFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    CosFwdKernel as _CosFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    ErfFwdKernel as _ErfFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    ExpFwdKernel as _ExpFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    Expm1FwdKernel as _Expm1FwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    FloorFwdKernel as _FloorFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    IntIdentityFwdKernel as _IntIdentityFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    Log1pFwdKernel as _Log1pFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    LogFwdKernel as _LogFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    NegFwdKernel as _NegFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    ReciprocalFwdKernel as _ReciprocalFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    RoundFwdKernel as _RoundFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    RsqrtFwdKernel as _RsqrtFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    SignFwdKernel as _SignFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    SinFwdKernel as _SinFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    SqrtFwdKernel as _SqrtFwdKernel,
)
from tileops._kernels.elementwise.math_unary import (
    TruncFwdKernel as _TruncFwdKernel,
)
from tileops._kernels.kernel_base import CompiledProgram, Entry
from tileops.musa.kernels.elementwise._base import MusaKernel
from tileops.musa.kernels.elementwise._division import float32_quotient
from tileops.musa.kernels.elementwise.abs import abs_fp16_packed
from tileops.musa.kernels.elementwise.log1p import log1p_f32
from tileops.musa.kernels.elementwise.neg import neg_fp16
from tileops.musa.kernels.elementwise.rsqrt import rsqrt_16bit


class AbsFwdKernel(MusaKernel, _AbsFwdKernel):
    def _compile(self, cfg):
        threads = cfg["threads"]
        items = cfg["num_per_thread"]
        if (
            self.dtype != torch.float16
            or self.strategy != "register_copy"
            or items * self.dtype.itemsize != VECTOR_ACCESS_BYTES
            or self.N_total % (threads * items)
        ):
            return super()._compile(cfg)

        vectorized = CompiledProgram(abs_fp16_packed(self.N_total, threads))

        def launch(source):
            if source.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(self._compile_scalar_abs)(source)
            return vectorized(source)

        return launch

    def _compile_scalar_abs(self, cfg):
        return self.kernel(cfg["threads"], 1)


class _IntegerUnaryKernel(MusaKernel, UnaryKernel, UnaryElementwiseFwdInterface):
    SUPPORTED_DTYPES = INT_DTYPES


def _integer_negate(x):
    # Unsigned subtraction preserves wraparound at the signed minimum without
    # a signed-overflow operation or a lossy floating-point conversion.
    dtype = str(x.dtype)
    unsigned = dtype if dtype.startswith("u") else "u" + dtype
    return T.cast(T.cast(0, unsigned) - T.cast(x, unsigned), dtype)


class AbsIntFwdKernel(_IntegerUnaryKernel):
    @staticmethod
    def op_func(x):
        return T.if_then_else(x < T.cast(0, x.dtype), _integer_negate(x), x)


class CeilFwdKernel(MusaKernel, _CeilFwdKernel):
    pass


class CosFwdKernel(MusaKernel, _CosFwdKernel):
    pass


class ErfFwdKernel(MusaKernel, _ErfFwdKernel):
    @staticmethod
    def op_func(source):
        if str(source.dtype) not in ("float16", "bfloat16"):
            return _ErfFwdKernel.op_func(source)

        def polynomial(wide):
            one = T.cast(1.0, "float32")

            def horner(scaled):
                base = one - scaled * scaled

                def evaluate(argument):
                    accum = T.cast(_POLY_COEFFS[0] * _CLAMP, "float32")
                    for coeff in _POLY_COEFFS[1:]:
                        accum = accum * argument + T.cast(coeff * _CLAMP, "float32")
                    return scaled * accum

                return bound(base, evaluate)

            normalized = wide * T.cast(1.0 / _CLAMP, "float32")
            return bound(T.min(T.max(normalized, -one), one), horner)

        return keep_nan(T.cast(source, "float32"), polynomial)


class ExpFwdKernel(MusaKernel, _ExpFwdKernel):
    pass


class Expm1FwdKernel(MusaKernel, _Expm1FwdKernel):
    pass


class FloorFwdKernel(MusaKernel, _FloorFwdKernel):
    @property
    def default_config(self):
        config = super().default_config
        if self.build_target.arch != 31 or self.dtype.itemsize != 2:
            return config
        threads = 256
        items = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        if (
            config["num_per_thread"] == items
            and self.N_total % (threads * items) == 0
            and self.N_total >= 2 * self._resident_threads() * items
            and self.N_total * self.dtype.itemsize
            <= torch.musa.get_device_properties(self.device_index).L2_cache_size
        ):
            config["threads"] = threads
        return config


class IntIdentityFwdKernel(MusaKernel, _IntIdentityFwdKernel):
    pass


class Log1pFwdKernel(MusaKernel, _Log1pFwdKernel):
    @property
    def default_config(self):
        cfg = super().default_config
        if self.dtype_str == "float32" and cfg["num_per_thread"] > 1:
            cfg.update(threads=256, num_per_thread=2)
        return cfg

    def _compile(self, cfg):
        if self.N_total and self.dtype_str == "float32":
            return log1p_f32.compile(self.N_total, cfg["threads"], cfg["num_per_thread"])
        return super()._compile(cfg)


class LogFwdKernel(MusaKernel, _LogFwdKernel):
    pass


class NegFwdKernel(MusaKernel, _NegFwdKernel):
    _VECTOR_THREADS = 256

    @property
    def _use_vector_neg(self):
        if self.dtype != torch.float16 or self.strategy != "register_copy":
            return False
        props = torch.musa.get_device_properties(self.device_index)
        items = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        resident_threads = props.multi_processor_count * props.max_threads_per_multi_processor
        return (
            self.N_total * self.dtype.itemsize <= props.L2_cache_size
            and self.N_total % (self._VECTOR_THREADS * items) == 0
            and self.N_total >= 2 * resident_threads * items
        )

    @property
    def default_config(self):
        config = super().default_config
        if self._use_vector_neg:
            config.update(
                threads=self._VECTOR_THREADS,
                num_per_thread=VECTOR_ACCESS_BYTES // self.dtype.itemsize,
            )
        return config

    def _compile(self, cfg):
        if (
            cfg["threads"] != self._VECTOR_THREADS
            or cfg["num_per_thread"] * self.dtype.itemsize != VECTOR_ACCESS_BYTES
            or not self._use_vector_neg
        ):
            return super()._compile(cfg)

        vectorized = CompiledProgram(neg_fp16(self.N_total, cfg["threads"]))

        def launch(source):
            if source.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(self._compile_scalar_neg)(source)
            return vectorized(source)

        return launch

    def _compile_scalar_neg(self, cfg):
        return self.kernel(cfg["threads"], 1)


class NegIntFwdKernel(_IntegerUnaryKernel):
    @staticmethod
    def op_func(x):
        return _integer_negate(x)


class ReciprocalFwdKernel(MusaKernel, _ReciprocalFwdKernel):
    @staticmethod
    def op_func(x):
        if x.dtype == "float32":
            return T.ieee_fdiv(T.float32(1), x)
        return float32_quotient(str(x.dtype), T.cast(1.0, "float32"), T.cast(x, "float32"))

    @property
    def fast_func(self):
        return super().fast_func if self.dtype_str == "float32" else None


class RoundDecimalsFwdKernel(MusaKernel, UnaryKernel, RoundFwdInterface):
    SUPPORTED_DTYPES = FLOAT_DTYPES + INT_DTYPES

    @classmethod
    def refusal(cls, call: RoundCall):
        if call.decimals == 0:
            return "handled by round or round_int"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: RoundCall) -> Entry:
        return call, lambda: cls(call.n_total, call.dtype, call.decimals)

    def __init__(self, N_total, dtype, decimals, config=None):
        self.decimals = decimals
        try:
            self.scale = math.pow(10.0, abs(decimals))
        except OverflowError:
            self.scale = math.inf
        if self.scale > 3.4028234663852886e38:
            self.scale = math.inf
        super().__init__(N_total, dtype, config)

    def _op_func_name(self):
        return f"{super()._op_func_name()}|decimals={self.decimals}"

    @property
    def op_func(self):
        scale = self.scale
        negative = self.decimals < 0

        def round_decimal(x):
            # Preserve the workload's FP32 intermediate and round-to-even rule.
            value = T.cast(x, "float32")
            factor = T.cast(scale, "float32")
            if negative:
                return T.nearbyint(T.ieee_fdiv(value, factor)) * factor
            return T.ieee_fdiv(T.nearbyint(value * factor), factor)

        return round_decimal


class RoundFwdKernel(MusaKernel, _RoundFwdKernel):
    @staticmethod
    def op_func(source):
        """Round in FP32, where adding 2**23 rounds magnitudes to even integers."""
        if str(source.dtype) not in ("float16", "bfloat16"):
            return _RoundFwdKernel.op_func(source)

        values = T.cast(source, "float32")
        magnitude = T.abs(values)
        bias = T.float32(8388608.0)
        rounded = T.copysign(T.ieee_sub(T.ieee_add(magnitude, bias), bias), values)
        return T.Select(magnitude < bias, rounded, values)


class RsqrtFwdKernel(MusaKernel, _RsqrtFwdKernel):
    def _compile(self, cfg):
        tile = cfg["threads"] * cfg["num_per_thread"]
        if (
            self.build_target.arch != 31
            or self.dtype not in (torch.float16, torch.bfloat16)
            or self.strategy != "register_copy"
            or cfg["num_per_thread"] * self.dtype.itemsize != VECTOR_ACCESS_BYTES
            or self.N_total % tile
        ):
            return super()._compile(cfg)

        props = torch.musa.get_device_properties(self.device_index)
        resident_threads = props.multi_processor_count * props.max_threads_per_multi_processor
        working_set_bytes = 2 * self.N_total * self.dtype.itemsize
        packets = 1
        if (
            working_set_bytes > props.L2_cache_size
            and self.N_total % (2 * tile) == 0
            and self.N_total // (2 * tile) * cfg["threads"] >= resident_threads
        ):
            packets = 2
        vectorized = CompiledProgram(
            rsqrt_16bit.compile(self.N_total, self.dtype_str, cfg["threads"], packets)
        )

        def launch(source):
            if source.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(self._compile_scalar_rsqrt)(source)
            return vectorized(source)

        return launch

    def _compile_scalar_rsqrt(self, cfg):
        return self.kernel(cfg["threads"], 1)


class SignFwdKernel(MusaKernel, _SignFwdKernel):
    pass


class SignIntFwdKernel(_IntegerUnaryKernel):
    @staticmethod
    def op_func(x):
        zero = T.cast(0, x.dtype)
        one = T.cast(1, x.dtype)
        if str(x.dtype).startswith("u"):
            return T.cast(x != zero, x.dtype)
        return T.if_then_else(x > zero, one, T.if_then_else(x < zero, -one, zero))


class SinFwdKernel(MusaKernel, _SinFwdKernel):
    pass


class SqrtFwdKernel(MusaKernel, _SqrtFwdKernel):
    @property
    def default_config(self):
        config = super().default_config
        if self.dtype.itemsize == 2 and config["num_per_thread"] == 16:
            props = torch.musa.get_device_properties(self.device_index)
            if (props.major, props.minor) == (
                3,
                1,
            ) and self.N_total * self.dtype.itemsize > props.L2_cache_size:
                config["threads"] = 64
        return config


class TruncFwdKernel(MusaKernel, _TruncFwdKernel):
    pass
