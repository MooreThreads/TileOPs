import functools
from dataclasses import replace

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import WARP_LANES
from tileops._kernels.norm.batch_norm_infer import BatchNormFwdInferKernel
from tileops._kernels.norm.call_spec import BatchNormCall
from tileops._kernels.norm.instance_norm import (
    InstanceNormKernel as _InstanceNormKernel,
)
from tileops._kernels.norm.instance_norm import (
    InstanceNormNoAffineKernel as _InstanceNormNoAffineKernel,
)
from tileops.musa.kernels.norm._base import MusaNormKernel

_INFER_THREADS = 128
_INFER_VECTOR = 8
_INFER_TILE = _INFER_THREADS * _INFER_VECTOR

_TAIL_THREADS = 256
_TAIL_VECTOR = 4


@functools.lru_cache(maxsize=32)
def _instance_norm_tail(rows, spatial, channels, eps, dtype, affine):
    warps = _TAIL_THREADS // WARP_LANES

    @T.macro
    def normalize(x, weight, bias, y):
        with T.Kernel(rows, threads=_TAIL_THREADS) as row:
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            base = thread * _TAIL_VECTOR
            warp_moments = T.alloc_shared((2, warps), "float32")
            held = T.alloc_local((_TAIL_VECTOR,), "float32")
            data = T.alloc_local((_TAIL_VECTOR,), dtype)
            anchor = T.cast(x[row, 0], "float32")
            if affine:
                gamma = T.cast(weight[row % channels], "float32")
                beta = T.cast(bias[row % channels], "float32")
            subtotal = T.alloc_var("float32", 0.0)
            square = T.alloc_var("float32", 0.0)
            if base < spatial:
                for item in T.vectorized(_TAIL_VECTOR):
                    data[item] = x[row, base + item]
                for item in T.unroll(_TAIL_VECTOR):
                    held[item] = T.cast(data[item], "float32") - anchor
                    subtotal += held[item]
                    square += held[item] * held[item]
            subtotal = T.warp_reduce_sum(subtotal)
            square = T.warp_reduce_sum(square)
            if lane == 0:
                warp_moments[0, thread // WARP_LANES] = subtotal
                warp_moments[1, thread // WARP_LANES] = square
            T.sync_threads()
            subtotal = warp_moments[0, lane % warps]
            square = warp_moments[1, lane % warps]
            for stage in T.unroll(warps.bit_length() - 1):
                subtotal += T.shfl_xor(subtotal, 1 << stage)
                square += T.shfl_xor(square, 1 << stage)
            offset = subtotal * (1.0 / spatial)
            rstd = T.rsqrt(square * (1.0 / spatial) - offset * offset + eps)
            if base < spatial:
                for item in T.unroll(_TAIL_VECTOR):
                    value = (held[item] - offset) * rstd
                    if affine:
                        value = value * gamma + beta
                    data[item] = T.cast(value, dtype)
                for item in T.vectorized(_TAIL_VECTOR):
                    y[row, base + item] = data[item]

    if affine:

        @T.prim_func
        def with_affine(
            x: T.Tensor((rows, spatial), dtype),
            weight: T.Tensor((channels,), dtype),
            bias: T.Tensor((channels,), dtype),
            y: T.Tensor((rows, spatial), dtype),
        ):
            normalize(x, weight, bias, y)

        return tilelang.compile(with_affine, out_idx=[-1], target="musa")

    @T.prim_func
    def no_affine(x: T.Tensor((rows, spatial), dtype), y: T.Tensor((rows, spatial), dtype)):
        normalize(x, None, None, y)

    return tilelang.compile(no_affine, out_idx=[-1], target="musa")


class _InstanceNormTailKernel(MusaNormKernel):
    def _held_row_vector(self) -> int | None:
        """Use the guarded staged reduction for a block row with a partial warp of vectors."""
        vector = super()._held_row_vector()
        if vector is not None and self._warp_row_vector() is None and self.D // vector % WARP_LANES:
            return None
        return vector

    def forward(self, x, running_mean=None, running_var=None, weight=None, bias=None):
        if (
            self.dtype.itemsize == 2
            and _TAIL_THREADS * _TAIL_VECTOR // 2 < self.D <= _TAIL_THREADS * _TAIL_VECTOR
            and self._warp_row_vector() is None
            and self.D % _TAIL_VECTOR == 0
            and x.storage_offset() % _TAIL_VECTOR == 0
        ):
            affine = weight is not None
            shape = x.shape
            rows = x.reshape(-1, self.D)
            kernel = _instance_norm_tail(
                rows.shape[0],
                self.D,
                self.num_groups if affine else 1,
                self.eps,
                self.dtype_str,
                affine,
            )
            y = kernel(rows, weight, bias) if affine else kernel(rows)
            return y.reshape(shape)
        return super().forward(x, running_mean, running_var, weight, bias)


class InstanceNormKernel(_InstanceNormTailKernel, _InstanceNormKernel):
    pass


class InstanceNormNoAffineKernel(_InstanceNormTailKernel, _InstanceNormNoAffineKernel):
    pass


@functools.lru_cache(maxsize=32)
def _instance_norm_infer_fp16(batch, channels, spatial, eps):
    """Fuse the affine casts into a register-only, 16-byte vectorized map."""
    tiles_per_channel = spatial // _INFER_TILE

    @tilelang.jit(out_idx=[-1], target="musa")
    def _kernel():
        @T.prim_func
        def main(
            x: T.Tensor((batch, channels, spatial), "float16"),
            weight: T.Tensor((channels,), "float16"),
            bias: T.Tensor((channels,), "float16"),
            mean: T.Tensor((channels,), "float32"),
            variance: T.Tensor((channels,), "float32"),
            y: T.Tensor((batch, channels, spatial), "float16"),
        ):
            with T.Kernel(batch * channels * tiles_per_channel, threads=_INFER_THREADS) as block:
                sample = block // (channels * tiles_per_channel)
                channel = block // tiles_per_channel % channels
                base = (block % tiles_per_channel) * _INFER_TILE
                base += T.get_thread_binding() * _INFER_VECTOR
                values = T.alloc_local((_INFER_VECTOR,), "float16")
                result = T.alloc_local((_INFER_VECTOR,), "float16")
                for item in T.vectorized(_INFER_VECTOR):
                    values[item] = x[sample, channel, base + item]
                center = T.cast(T.cast(mean[channel], "float16"), "float32")
                var = T.cast(T.cast(variance[channel], "float16"), "float32")
                scale = T.rsqrt(var + eps) * T.cast(weight[channel], "float32")
                shift = T.cast(bias[channel], "float32")
                for item in T.unroll(_INFER_VECTOR):
                    result[item] = T.cast(
                        (T.cast(values[item], "float32") - center) * scale + shift, "float16"
                    )
                for item in T.vectorized(_INFER_VECTOR):
                    y[sample, channel, base + item] = result[item]

        return main

    return _kernel()


class InstanceNormRunningStatsKernel(MusaNormKernel, BatchNormFwdInferKernel):
    general = False

    def __init__(self, batch, channels, spatial, dtype, eps, has_weight, has_bias, *, device_index):
        self._vector_infer = (
            (batch, channels, spatial, eps)
            if dtype == torch.float16 and spatial % _INFER_TILE == 0 and has_weight and has_bias
            else None
        )
        super().__init__(
            batch,
            channels,
            spatial,
            dtype,
            eps,
            input_dtype_params=True,
            has_weight=has_weight,
            has_bias=has_bias,
            device_index=device_index,
        )
        self.kernel = replace(self.kernel, target="musa", compile_flags=["-O3", "-DENABLE_BF16"])

    @property
    def autotune_configs(self):
        if self._vector_infer is not None:
            return None
        return super().autotune_configs

    @classmethod
    def entry_for(cls, call: BatchNormCall):
        args = (
            call.n,
            call.c,
            call.spatial,
            call.dtype,
            call.eps,
            call.has_weight,
            call.has_bias,
        )
        index = call.device.index if call.device is not None else None
        return (*args, index), lambda: cls(*args, device_index=index)

    def forward(
        self,
        x: torch.Tensor,
        running_mean: torch.Tensor,
        running_var: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if self._vector_infer is not None:
            kernel = _instance_norm_infer_fp16(*self._vector_infer)
            batch, channels, spatial, _ = self._vector_infer
            y = kernel(x.reshape(batch, channels, spatial), weight, bias, running_mean, running_var)
            return y.reshape(x.shape)
        return super().forward(x, running_mean, running_var, weight, bias)
