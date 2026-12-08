"""MUSA clamp kernels."""

import tilelang
import tilelang.language as T
import torch
from tvm import tirx

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.elementwise._nan import nan_max, nan_min
from tileops._kernels.elementwise.clamp import (
    ClampFwdKernel as _ClampFwdKernel,
)
from tileops._kernels.elementwise.clamp import (
    ClampTensorFwdKernel as _ClampTensorFwdKernel,
)
from tileops.musa.kernels.elementwise._base import MusaKernel


class ClampFwdKernel(MusaKernel, _ClampFwdKernel):
    @property
    def default_config(self):
        config = super().default_config
        if self.dtype == torch.bfloat16 and config["strategy"] == "register_copy":
            items = 2 * (VECTOR_ACCESS_BYTES // self.dtype.itemsize)
            block = config["threads"] * items
            if (
                self.N_total % block == 0
                and self.N_total // block >= 2 * self.build_target.sm_count
            ):
                config["num_per_thread"] = items
        return config

    def _make_op_func(self, min_val, max_val):
        """Match torch.musa's scalar clamp ordering for inverted bounds."""
        if min_val is None or max_val is None or min_val <= max_val:
            return super()._make_op_func(min_val, max_val)

        def op_func(value):
            lo, hi = T.cast(min_val, value.dtype), T.cast(max_val, value.dtype)
            return nan_max(nan_min(value, hi), lo)

        return op_func


@tilelang.jit(out_idx=[3], target="musa")
def _clamp_channel_fp32(elements, channels, inner, threads):
    width = VECTOR_ACCESS_BYTES // 4
    tile = threads * width

    @T.prim_func
    def main(
        x: T.Tensor((elements,), "float32"),
        lo: T.Tensor((channels,), "float32"),
        hi: T.Tensor((channels,), "float32"),
        out: T.Tensor((elements,), "float32"),
    ):
        with T.Kernel(T.ceildiv(elements, tile), threads=threads) as block:
            index = (block * threads + T.get_thread_binding()) * width
            if elements % tile == 0 or index < elements:
                channel = index // inner % channels
                lower = lo[channel]
                upper = hi[channel]
                values = T.alloc_local((width,), "float32")
                for item in T.vectorized(width):
                    values[item] = x[index + item]
                for item in T.unroll(width):
                    value = values[item]
                    bounded = tirx.Select(value < lower, lower, value)
                    result = tirx.Select(bounded < upper, bounded, upper)
                    values[item] = tirx.Select(
                        tirx.any(T.isnan(value), T.isnan(lower), T.isnan(upper)),
                        T.float32(float("nan")),
                        result,
                    )
                for item in T.vectorized(width):
                    out[index + item] = values[item]

    return main


class ClampTensorFwdKernel(MusaKernel, _ClampTensorFwdKernel):
    def _compile_strided(self, cfg, coalesced_shape, strides, numels, dtypes):
        width = VECTOR_ACCESS_BYTES // 4
        threads = 256
        if (
            dtypes == ("float32", "float32", "float32")
            and len(coalesced_shape) in (2, 3)
            and numels == (self.N_total, coalesced_shape[-2], coalesced_shape[-2])
            and strides[0][-1] == 1
            and strides[1] == strides[2]
            and strides[1] in ((1, 0), (0, 1, 0))
            and coalesced_shape[-1] % width == 0
            and self.N_total >= 2 * self.build_target.sm_count * threads * width
            and cfg == self.default_config
        ):
            return _clamp_channel_fp32.compile(
                self.N_total, numels[1], coalesced_shape[-1], threads
            )
        return super()._compile_strided(cfg, coalesced_shape, strides, numels, dtypes)
