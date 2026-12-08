"""MUSA causal convolution for packed prefill, decode, and draft verification."""

from dataclasses import replace

import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.mamba.call_spec import CausalConv1dUpdateCall
from tileops._kernels.mamba.causal_conv1d import (
    CausalConv1dKernel,
    CausalConv1dUpdateKernel,
    CausalConv1dUpdateRegisterKernel,
    _causal_conv1d_update_register_kernel,
    _state_refusal,
    _vector,
)
from tileops.musa.kernels.constants import MAX_GRID_X_BLOCKS
from tileops.musa.kernels.mamba.causal_conv1d_prefill import advance, convolve
from tileops.musa.kernels.mamba.causal_conv1d_window import register_window

__all__ = ["MusaCausalConv1dKernel", "MusaCausalConv1dUpdateKernel"]

_DIRECT_THREADS = 128
_DIRECT_VEC = 4
_DIRECT_ROWS = 8
_MAX_DIRECT_SPAN = 32
_WINDOW_THREADS = 128
_WINDOW_VEC = 2
_WINDOW_ROWS = 8


def _register_update(state_len, dtype, rollback):
    return not rollback and state_len * dtype.itemsize > 128


class MusaCausalConv1dKernel(CausalConv1dKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def __init__(
        self,
        dim,
        width,
        dtype,
        has_bias,
        has_init,
        silu,
        config=None,
        device_index=None,
        *,
        pooled=False,
        dilation,
        state_len,
        weight_dtype,
        x_stride,
    ):
        super().__init__(
            dim,
            width,
            dtype,
            has_bias,
            has_init,
            silu,
            config,
            device_index,
            pooled=pooled,
            dilation=dilation,
            state_len=state_len,
            weight_dtype=weight_dtype,
            x_stride=x_stride,
        )
        self.kernel = replace(
            self.kernel,
            target="musa",
            compile_flags=["-O3", "-DENABLE_BF16"],
            pass_configs={"tl.disable_thread_storage_sync": True},
        )
        span = (width - 1) * dilation
        self._direct = (
            self.build_target.arch == 31
            and dilation > 1
            and span <= _MAX_DIRECT_SPAN
            and weight_dtype == dtype
            and dim % _DIRECT_VEC == x_stride % _DIRECT_VEC == 0
        )
        self._direct_convolution = (
            dim,
            width,
            dilation,
            x_stride,
            state_len,
            self.dtype_str,
            self.dtype_to_str(weight_dtype),
            has_bias,
            has_init,
            pooled,
            silu,
        )
        self._direct_state = (dim, span, x_stride, state_len, self.dtype_str, has_init, pooled)
        self._window = (
            self.build_target.arch == 31
            and dilation == 1
            and weight_dtype == dtype
            and dim % _WINDOW_VEC == x_stride % _WINDOW_VEC == 0
        )
        self._window_convolution = (
            dim,
            width,
            x_stride,
            state_len,
            self.dtype_str,
            has_bias,
            has_init,
            pooled,
            silu,
        )

    def _compile(self, cfg: dict, resident: int):
        return super()._compile(cfg, 0)

    def _compile_direct(self, cfg):
        return (
            convolve(*self._direct_convolution, _DIRECT_THREADS, _DIRECT_VEC, _DIRECT_ROWS),
            advance(*self._direct_state),
        )

    def _compile_window(self, cfg):
        return (
            register_window(*self._window_convolution, _WINDOW_THREADS, _WINDOW_VEC, _WINDOW_ROWS),
            advance(*self._direct_state),
        )

    def forward(
        self,
        x,
        weight,
        conv_state,
        cu_seqlens,
        bias=None,
        has_initial_state=None,
        cache_indices=None,
    ):
        total, dim = x.shape
        batch = cu_seqlens.numel() - 1
        if self._window:
            threads, vec, rows = _WINDOW_THREADS, _WINDOW_VEC, _WINDOW_ROWS
            compile_program = self._compile_window
        else:
            threads, vec, rows = _DIRECT_THREADS, _DIRECT_VEC, _DIRECT_ROWS
            compile_program = self._compile_direct
        block_d = threads * vec
        blocks = ((dim + block_d - 1) // block_d) * ((total + rows - 1) // rows)
        state_blocks = ((dim + _DIRECT_THREADS - 1) // _DIRECT_THREADS) * batch
        if (
            not (self._window or self._direct)
            or self.config != self.default_config
            or not 2 * self.build_target.sm_count <= blocks <= MAX_GRID_X_BLOCKS
            or not 0 < state_blocks <= MAX_GRID_X_BLOCKS
            or total * self.x_stride > MAX_GRID_X_BLOCKS
            or conv_state.numel() > MAX_GRID_X_BLOCKS
            or x.data_ptr() % (vec * x.element_size()) != 0
        ):
            return super().forward(
                x, weight, conv_state, cu_seqlens, bias, has_initial_state, cache_indices
            )
        output = x.new_empty(x.shape)
        if bias is None:
            bias = weight.view(-1)[:dim]
        flags = (
            cu_seqlens.view(torch.uint8)[:batch]
            if has_initial_state is None
            else has_initial_state.view(torch.uint8)
        )
        slots = cu_seqlens[:-1] if cache_indices is None else cache_indices
        read, write = self.program(compile_program)
        read(x, weight, conv_state, cu_seqlens, bias, flags, slots, output)
        write(x, conv_state, cu_seqlens, flags, slots)
        return output

    def request_tune(self) -> None:
        return None


class MusaCausalConv1dUpdateKernel(CausalConv1dUpdateKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    @classmethod
    def refusal(cls, call: CausalConv1dUpdateCall) -> str | None:
        if not call.varlen and _register_update(call.state_len, call.dtype, call.rollback):
            return _state_refusal(call) or Kernel.refusal.__func__(cls, call)
        return super().refusal(call)

    def __init__(
        self,
        dim: int,
        width: int,
        dilation: int,
        state_len: int,
        dtype: torch.dtype,
        weight_dtype: torch.dtype,
        has_bias: bool,
        silu: bool,
        pooled: bool,
        varlen: bool,
        rollback: bool,
        device_index: int | None = None,
    ) -> None:
        self.register_update = not varlen and _register_update(state_len, dtype, rollback)
        super().__init__(
            dim, width, dilation, state_len, dtype, weight_dtype, has_bias, silu, pooled,
            varlen, rollback, device_index,
        )  # fmt: skip
        if self.register_update:
            self.kernel = _causal_conv1d_update_register_kernel(
                dim, width, self.dtype_str, self.dtype_to_str(weight_dtype), dilation,
                state_len, has_bias, silu, _vector(dim, dtype), pooled,
            )  # fmt: skip
        self.kernel = replace(self.kernel, target="musa", compile_flags=["-O3", "-DENABLE_BF16"])

    @property
    def default_config(self) -> dict:
        return {"threads": 128} if self.register_update else super().default_config

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        bias: torch.Tensor | None = None,
        conv_state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.register_update:
            return CausalConv1dUpdateRegisterKernel.forward(
                self, x, weight, conv_state, bias, conv_state_indices
            )
        return super().forward(
            x, weight, conv_state, bias, conv_state_indices, num_accepted_tokens, query_start_loc
        )

    def request_tune(self) -> None:
        return None
