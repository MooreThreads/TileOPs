"""Activation kernels for the MUSA target."""

import tilelang.language as T

from tileops._kernels.constants import LOG2E, VECTOR_ACCESS_BYTES
from tileops._kernels.elementwise._division import quartered_fdiv
from tileops._kernels.elementwise._nan import bound
from tileops._kernels.elementwise.activations import _GELU_TANH_COEFF, _SQRT_2_OVER_PI
from tileops._kernels.elementwise.activations import (
    ELUFwdKernel as _ELUFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    GELUAndMulFwdKernel as _GELUAndMulFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    GELUFwdKernel as _GELUFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    GELUTanhAndMulFwdKernel as _GELUTanhAndMulFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    GELUTanhFwdKernel as _GELUTanhFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    HardsigmoidFwdKernel as _HardsigmoidFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    HardswishFwdKernel as _HardswishFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    HardtanhFwdKernel as _HardtanhFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    LeakyReLUFwdKernel as _LeakyReLUFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    MishFwdKernel as _MishFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    ReLUFwdKernel as _ReLUFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    SELUFwdKernel as _SELUFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    SigmoidFwdKernel as _SigmoidFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    SiLUAndMulFwdKernel as _SiLUAndMulFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    SiLUFwdKernel as _SiLUFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    SoftplusFwdKernel as _SoftplusFwdKernel,
)
from tileops._kernels.elementwise.activations import (
    TanhFwdKernel as _TanhFwdKernel,
)
from tileops._kernels.kernel_base import CompiledProgram
from tileops.musa.kernels.elementwise._base import MusaKernel
from tileops.musa.kernels.elementwise._division import float32_quotient
from tileops.musa.kernels.elementwise.relu import relu_16bit, relu_register


class ReLUFwdKernel(MusaKernel, _ReLUFwdKernel):
    @staticmethod
    def op_func(x):
        """Match Torch MUSA's canonical 16-bit NaN and preserve negative zero."""
        if str(x.dtype) in ("float16", "bfloat16"):
            return relu_16bit(x)
        return _ReLUFwdKernel.op_func(x)

    def _register_schedule(self):
        if self.dtype_str not in ("float16", "bfloat16") or self.strategy != "register_copy":
            return None
        small_threads = 64
        blocks, tail = divmod(self.N_total, small_threads)
        multiprocessors = self.build_target.sm_count
        if tail == 0 and 0 < blocks <= 2 * multiprocessors:
            return small_threads, 1, 1
        threads, chunks = 128, 2
        width = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        blocks, tail = divmod(self.N_total, threads * width * chunks)
        if tail == 0 and blocks >= 4 * multiprocessors:
            return threads, width, chunks
        return None

    @property
    def default_config(self) -> dict:
        config = super().default_config
        if (schedule := self._register_schedule()) is not None:
            threads, width, chunks = schedule
            return {**config, "threads": threads, "num_per_thread": width * chunks}
        thread_group, wide_elements_per_thread = 128, 8
        default_tile = config["threads"] * config["num_per_thread"]
        group_tile = thread_group * wide_elements_per_thread
        max_groups = 4
        if self.N_total <= max_groups * group_tile:
            groups = self.N_total // group_tile
            if groups * group_tile > default_tile:
                config.update(
                    threads=groups * thread_group, num_per_thread=wide_elements_per_thread
                )
        else:
            config.update(num_per_thread=32 if self.dtype.itemsize <= 2 else 16)
        return config

    def _compile(self, cfg):
        schedule = self._register_schedule()
        if schedule is None:
            return super()._compile(cfg)
        threads, width, chunks = schedule
        if (cfg["threads"], cfg["num_per_thread"]) != (threads, width * chunks):
            return super()._compile(cfg)
        register = relu_register(self.N_total, self.dtype_str, threads, width, chunks)
        if width == 1:
            return register
        aligned = CompiledProgram(register)

        def launch(source):
            if source.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(self._compile_scalar_relu)(source)
            return aligned(source)

        return launch

    def _compile_scalar_relu(self, cfg):
        return self.kernel(cfg["threads"], 1)


class ELUFwdKernel(MusaKernel, _ELUFwdKernel):
    pass


class GELUAndMulFwdKernel(MusaKernel, _GELUAndMulFwdKernel):
    @property
    def default_config(self) -> dict:
        config = super().default_config
        threads, num_per_thread = 128, 2
        tile = threads * num_per_thread
        if self.dtype_str != "bfloat16" or self.N % tile:
            return config
        blocks = self.M * (self.N // tile)
        multiprocessors = self.build_target.sm_count
        if (
            blocks <= multiprocessors <= 2 * blocks
            and tile < config["threads"] * config["num_per_thread"]
        ):
            config.update(threads=threads, num_per_thread=num_per_thread)
        return config

    @staticmethod
    def activation_func(x):
        y = _GELUAndMulFwdKernel.activation_func(x)
        return T.if_then_else(x == T.cast(float("-inf"), x.dtype), T.cast(-0.0, x.dtype), y)


class GELUFwdKernel(MusaKernel, _GELUFwdKernel):
    def _uses_native_gelu(self):
        return self.build_target.arch == 31 and self.dtype_str in ("float16", "bfloat16")

    @property
    def default_config(self) -> dict:
        config = super().default_config
        if self.strategy != "register_copy" or not self._uses_native_gelu():
            return config
        multiprocessors = self.build_target.sm_count
        wide_threads, wide_values = 256, 16
        blocks, tail = divmod(self.N_total, wide_threads * wide_values)
        if not tail and blocks >= 4 * multiprocessors:
            config.update(threads=wide_threads, num_per_thread=wide_values)
        else:
            short_threads, short_values = 64, 2
            blocks, tail = divmod(self.N_total, short_threads * short_values)
            if not tail and 0 < blocks <= 2 * multiprocessors:
                config.update(threads=short_threads, num_per_thread=short_values)
        return config

    def _get_effective_op_func(self):
        if self._uses_native_gelu():
            return f"{self._op_func_name()}_mp31_native", self._native_gelu
        return super()._get_effective_op_func()

    @staticmethod
    def _native_gelu(x):
        return T.call_extern("float32", "__musa_gelu_f", T.cast(x, "float32"))

    @staticmethod
    def op_func(x):
        y = _GELUFwdKernel.op_func(x)
        return T.if_then_else(x == T.cast(float("-inf"), x.dtype), T.cast(-0.0, x.dtype), y)


class GELUTanhAndMulFwdKernel(MusaKernel, _GELUTanhAndMulFwdKernel):
    @property
    def default_config(self) -> dict:
        config = super().default_config
        threads, num_per_thread = 128, 2
        tile = threads * num_per_thread
        if self.dtype.itemsize != 2 or self.N % tile:
            return config
        blocks = self.M * (self.N // tile)
        multiprocessors = self.build_target.sm_count
        if (
            blocks <= multiprocessors <= 2 * blocks
            and tile < config["threads"] * config["num_per_thread"]
        ):
            config.update(threads=threads, num_per_thread=num_per_thread)
        return config

    @staticmethod
    def activation_func(x):
        """Use the exponential form of tanh, rounding it before adding one."""
        if x.dtype in ("float16", "bfloat16"):
            wide = T.cast(x, "float32")
            cube = wide * wide * wide
            correction = T.call_extern("float32", "__fmul_rn", T.float32(_GELU_TANH_COEFF), cube)
            inner = T.float32(_SQRT_2_OVER_PI) * (wide + correction)
            power = T.exp2(T.float32(2 * LOG2E) * T.abs(inner))
            recip = T.fast_rcp(T.float32(1) + power)
            magnitude = T.ieee_fmaf(T.float32(-2), recip, T.float32(1))
            tanh = T.copysign(magnitude, inner)
            return T.float32(0.5) * wide * (T.float32(1) + tanh)
        return _GELUTanhFwdKernel.op_func(x)


class GELUTanhFwdKernel(MusaKernel, _GELUTanhFwdKernel):
    pass


class HardsigmoidFwdKernel(MusaKernel, _HardsigmoidFwdKernel):
    pass


class HardswishFwdKernel(MusaKernel, _HardswishFwdKernel):
    @property
    def default_config(self) -> dict:
        config = super().default_config
        if self.build_target.arch != 31 or self.dtype.itemsize != 2:
            return config

        threads = 256
        vector = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        blocks, tail = divmod(self.N_total, threads * vector)
        if (
            self.strategy == "register_copy"
            and config["num_per_thread"] == vector
            and not tail
            and blocks >= 4 * self.build_target.sm_count
        ):
            config["threads"] = threads
        return config


class HardtanhFwdKernel(MusaKernel, _HardtanhFwdKernel):
    def _make_op_func(self, min_val, max_val):
        if self.dtype_str not in ("float16", "bfloat16") or not (min_val <= max_val):
            return super()._make_op_func(min_val, max_val)

        def op_func(value):
            lo = T.cast(min_val, "float32")
            hi = T.cast(max_val, "float32")
            wide = T.cast(value, "float32")
            clamped = T.min(T.max(wide, lo), hi)
            guarded = T.Select(T.isnan(wide), T.cast(float("nan"), "float32"), clamped)
            return T.cast(guarded, value.dtype)

        return op_func


class LeakyReLUFwdKernel(MusaKernel, _LeakyReLUFwdKernel):
    pass


class MishFwdKernel(MusaKernel, _MishFwdKernel):
    pass


class SELUFwdKernel(MusaKernel, _SELUFwdKernel):
    pass


def _musa_silu(x):
    wide = T.Cast("float32", x)
    one = T.cast(1.0, "float32")
    if x.dtype == "bfloat16":
        return _bf16_silu(wide)
    den = one + T.exp2(-wide * T.cast(LOG2E, "float32"))
    if x.dtype == "float16":
        # Keep large finite denominators in range and the activation nonzero
        # until the fused multiply (notably gate=-88 times an infinite value).
        return quartered_fdiv(wide, den)
    return float32_quotient(str(x.dtype), wide, den)


def _bf16_silu(wide):
    """Correct the reciprocal quotient before BF16 rounding, preserving exact zeros."""
    quarter = T.float32(0.25)
    numerator = quarter * wide
    denominator = quarter * (T.float32(1) + T.exp(-wide))

    def divide(den):
        def refine(reciprocal, quotient):
            residual = T.ieee_fmaf(-den, quotient, numerator)
            return bound(
                residual,
                lambda error: T.Select(
                    T.abs(error) > T.float32(0),
                    T.ieee_fmaf(error, reciprocal, quotient),
                    quotient,
                ),
            )

        return bound(
            T.fast_rcp(den),
            lambda reciprocal: bound(
                numerator * reciprocal, lambda quotient: refine(reciprocal, quotient)
            ),
        )

    return bound(denominator, divide)


class SiLUAndMulFwdKernel(MusaKernel, _SiLUAndMulFwdKernel):
    # Two vectors a thread is the slow form here: 1.54 ms against 0.054 ms on
    # 2048x14336 bfloat16, the width the guard path then takes.
    WIDE_BFLOAT16 = False

    @property
    def default_config(self) -> dict:
        config = super().default_config
        if self.dtype.itemsize != 2:
            return config
        multiprocessors = self.build_target.sm_count
        stock_tile = config["threads"] * config["num_per_thread"]
        blocks = self.M * ((self.N + stock_tile - 1) // stock_tile)
        scalar_threads = 512
        if (
            self.dtype_str == "bfloat16"
            and (self.row_scaled or self.swiglu_limit <= 0)
            and 2 * blocks < multiprocessors
            and scalar_threads < stock_tile
            and self.N % scalar_threads == 0
        ):
            return {**config, "threads": scalar_threads, "num_per_thread": 1}
        if self.row_scaled or self.swiglu_limit > 0:
            return config
        threads, items = 32, 2
        tile = threads * items
        if blocks < multiprocessors and tile < stock_tile and self.N % tile == 0:
            config.update(threads=threads, num_per_thread=items)
        elif (
            self.dtype_str == "bfloat16"
            and self.N % stock_tile == 0
            and multiprocessors <= blocks < 8 * multiprocessors
            and config["num_per_thread"] == 8
        ):
            config.update(num_per_thread=4)
        return config

    @staticmethod
    def activation_func(x):
        return _musa_silu(x)


class SiLUFwdKernel(MusaKernel, _SiLUFwdKernel):
    @property
    def default_config(self) -> dict:
        config = super().default_config
        threads = 2 * config["threads"]
        items = config["num_per_thread"]
        blocks, tail = divmod(self.N_total, threads * items)
        if (
            self.build_target.arch == 31
            and self.dtype_str == "bfloat16"
            and items * self.dtype.itemsize == VECTOR_ACCESS_BYTES
            and not tail
            and blocks >= 4 * self.build_target.sm_count
        ):
            config["threads"] = threads
        return config

    @staticmethod
    def op_func(x):
        return _musa_silu(x)


class SigmoidFwdKernel(MusaKernel, _SigmoidFwdKernel):
    @staticmethod
    def op_func(x):
        one = T.cast(1.0, "float32")
        wide = T.cast(x, "float32")
        den = one + T.exp2(-wide * T.cast(LOG2E, "float32"))
        return float32_quotient(str(x.dtype), one, den)


class SoftplusFwdKernel(MusaKernel, _SoftplusFwdKernel):
    pass


class TanhFwdKernel(MusaKernel, _TanhFwdKernel):
    pass
