import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.norm.call_spec import BatchNormBwdInterface, BatchNormCall
from tileops.musa.kernels.norm._base import MusaNormKernel

THREADS = 256
FP32_VECTOR = VECTOR_ACCESS_BYTES // torch.float32.itemsize
MAX_HELD_VALUES = 16


@functools.lru_cache(maxsize=32)
def _batch_norm_bwd_kernel(N, C, S, dtype):
    L = N * S
    accum = "float32"

    @tilelang.jit(out_idx=[-1])
    def _func(threads):
        chunks = -(-L // threads)

        @T.prim_func
        def main(
            grad_out: T.Tensor([N, C, S], dtype),
            x: T.Tensor([N, C, S], dtype),
            weight: T.Tensor([C], accum),
            mean: T.Tensor([C], accum),
            rstd: T.Tensor([C], accum),
            grad_weight: T.Tensor([C], accum),
            grad_bias: T.Tensor([C], accum),
            grad_x: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(C, threads=threads) as bc:
                tx = T.get_thread_binding()
                sum_g = T.alloc_local((1,), accum)
                sum_gx = T.alloc_local((1,), accum)
                shared_g = T.alloc_shared((threads,), accum)
                shared_gx = T.alloc_shared((threads,), accum)

                sum_g[0] = 0.0
                sum_gx[0] = 0.0
                for k in T.serial(chunks):
                    l = k * threads + tx
                    if l < L:
                        g = T.cast(grad_out[l // S, bc, l % S], accum)
                        x_hat = (T.cast(x[l // S, bc, l % S], accum) - mean[bc]) * rstd[bc]
                        sum_g[0] = sum_g[0] + g
                        sum_gx[0] = sum_gx[0] + g * x_hat

                shared_g[tx] = sum_g[0]
                shared_gx[tx] = sum_gx[0]
                T.sync_threads()
                for stage in T.serial(threads.bit_length() - 1):
                    stride = threads >> (stage + 1)
                    if tx < stride:
                        shared_g[tx] = shared_g[tx] + shared_g[tx + stride]
                        shared_gx[tx] = shared_gx[tx] + shared_gx[tx + stride]
                    T.sync_threads()

                if tx == 0:
                    grad_bias[bc] = shared_g[0]
                    grad_weight[bc] = shared_gx[0]

                for k in T.serial(chunks):
                    l = k * threads + tx
                    if l < L:
                        g = T.cast(grad_out[l // S, bc, l % S], accum)
                        x_hat = (T.cast(x[l // S, bc, l % S], accum) - mean[bc]) * rstd[bc]
                        grad_x[l // S, bc, l % S] = T.cast(
                            weight[bc]
                            * rstd[bc]
                            / T.cast(L, accum)
                            * (T.cast(L, accum) * g - shared_g[0] - x_hat * shared_gx[0]),
                            dtype,
                        )

        return main

    return _func


@functools.lru_cache(maxsize=32)
def _batch_norm_bwd_vector_kernel(batch, channels, spatial):
    length = batch * spatial
    width = FP32_VECTOR

    @tilelang.jit(out_idx=[-1])
    def kernel(threads):
        panels = -(-(spatial // width) // threads)
        warps = threads // WARP_LANES
        tail = spatial % (threads * width) != 0

        @T.prim_func
        def main(
            grad_out: T.Tensor((batch, channels, spatial), "float32"),
            x: T.Tensor((batch, channels, spatial), "float32"),
            weight: T.Tensor((channels,), "float32"),
            mean: T.Tensor((channels,), "float32"),
            rstd: T.Tensor((channels,), "float32"),
            grad_weight: T.Tensor((channels,), "float32"),
            grad_bias: T.Tensor((channels,), "float32"),
            grad_x: T.Tensor((batch, channels, spatial), "float32"),
        ):
            with T.Kernel(channels, threads=threads) as channel:
                lane = T.get_thread_binding()
                grad = T.alloc_local((batch, panels, width), "float32")
                xhat = T.alloc_local((batch, panels, width), "float32")
                output = T.alloc_local((width,), "float32")
                partials = T.alloc_shared((2, warps), "float32")
                bias = T.alloc_var("float32", 0.0)
                gain = T.alloc_var("float32", 0.0)
                avg = T.alloc_var("float32", mean[channel])
                inv_std = T.alloc_var("float32", rstd[channel])

                for sample in T.unroll(batch):
                    for panel in T.unroll(panels):
                        column = (panel * threads + lane) * width
                        if not tail or column < spatial:
                            for item in T.vectorized(width):
                                grad[sample, panel, item] = grad_out[sample, channel, column + item]
                                xhat[sample, panel, item] = x[sample, channel, column + item]
                            for item in T.unroll(width):
                                xhat[sample, panel, item] = (
                                    xhat[sample, panel, item] - avg
                                ) * inv_std
                                bias += grad[sample, panel, item]
                                gain += grad[sample, panel, item] * xhat[sample, panel, item]

                for stage in T.unroll(WARP_SHUFFLE_STAGES):
                    offset = T.int32(WARP_LANES // 2) >> stage
                    bias += T.shfl_xor(bias, offset)
                    gain += T.shfl_xor(gain, offset)
                if lane % WARP_LANES == 0:
                    partials[0, lane // WARP_LANES] = bias
                    partials[1, lane // WARP_LANES] = gain
                T.sync_threads()
                bias = partials[0, lane % warps]
                gain = partials[1, lane % warps]
                for stage in T.unroll(warps.bit_length() - 1):
                    offset = T.int32(warps // 2) >> stage
                    bias += T.shfl_xor(bias, offset)
                    gain += T.shfl_xor(gain, offset)

                if lane == 0:
                    grad_bias[channel] = bias
                    grad_weight[channel] = gain

                scale = T.alloc_var("float32", weight[channel] * inv_std / T.float32(length))
                for sample in T.unroll(batch):
                    for panel in T.unroll(panels):
                        column = (panel * threads + lane) * width
                        if not tail or column < spatial:
                            for item in T.unroll(width):
                                output[item] = scale * (
                                    T.float32(length) * grad[sample, panel, item]
                                    - bias
                                    - xhat[sample, panel, item] * gain
                                )
                            for item in T.vectorized(width):
                                grad_x[sample, channel, column + item] = output[item]

        return main

    return kernel


class BatchNormBwdKernel(MusaNormKernel, Kernel, BatchNormBwdInterface):
    general = False
    preferred_over = frozenset({"bwd_wide_musa", "bwd_split_musa"})

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        identity = (call.n, call.c, call.spatial, call.dtype)
        index = call.device.index if call.device is not None else None
        return (*identity, index), lambda: cls(*identity, device_index=index)

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype = torch.float16,
        config: dict | None = None,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.C = C
        self._unit_weight: torch.Tensor | None = None
        self.dtype = dtype
        self.kernel = _batch_norm_bwd_kernel(N, C, S, self.dtype_str)
        panels = -(-(S // FP32_VECTOR) // THREADS)
        self.vector_kernel = (
            _batch_norm_bwd_vector_kernel(N, C, S)
            if (
                self.build_target.arch == 31
                and dtype == torch.float32
                and 4 * self.build_target.sm_count <= C
                and S % FP32_VECTOR == 0
                and S // FP32_VECTOR >= THREADS // 2
                and N * panels * FP32_VECTOR <= MAX_HELD_VALUES
            )
            else None
        )
        self.init_config(config)

    @property
    def default_config(self) -> dict:
        return {"threads": THREADS}

    @property
    def autotune_configs(self) -> list[dict]:
        return [self.default_config]

    def forward(
        self,
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        mean: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._require_devices(grad_out=grad_out, x=x, weight=weight, mean=mean, rstd=rstd)
        if weight is None:
            if self._unit_weight is None:
                self._unit_weight = torch.ones(self.C, dtype=torch.float32, device=x.device)
            weight = self._unit_weight
        ncs = (x.shape[0], self.C, -1)
        grad_weight = torch.empty(self.C, device=x.device, dtype=torch.float32)
        grad_bias = torch.empty_like(grad_weight)
        vector = (
            self.vector_kernel is not None
            and self.config["threads"] == THREADS
            and (x.data_ptr() | grad_out.data_ptr()) % VECTOR_ACCESS_BYTES == 0
        )
        program = self.program(self._compile, vector)
        grad_x = program(
            grad_out.view(ncs), x.view(ncs), weight, mean, rstd, grad_weight, grad_bias
        )
        return grad_x.view(x.shape), grad_weight, grad_bias

    def _compile(self, cfg: dict, vector: bool = False):
        kernel = self.vector_kernel if vector else self.kernel
        return kernel(cfg["threads"])
