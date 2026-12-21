"""Adapt TileKernels device queries and FP4/FP8 lowering for MUSA."""

from dataclasses import replace
from functools import cache, partial
from importlib import import_module
from types import ModuleType

import torch


@cache
def _per_token_cast_musa():
    from tilelang import language as T

    original_scale = import_module("tile_kernels.quant.common").get_sf_and_inv
    musa_formats = (T.float4_e2m1fn, T.float8_e4m3fn)

    @T.macro
    def get_sf_and_inv(amax, out_config, sf_inv_dtype):
        if out_config.dtype in musa_formats and sf_inv_dtype == T.bfloat16:
            scale, inverse = original_scale(amax, out_config, T.float32)
            return scale, T.cast(inverse, T.bfloat16)
        else:
            return original_scale(amax, out_config, sf_inv_dtype)

    inplace = import_module("tile_kernels.quant.per_token_cast_and_cast_back_cuda")
    packed = import_module("tile_kernels.quant.per_token_cast_cuda")
    inplace.get_sf_and_inv = packed.get_sf_and_inv = get_sf_and_inv
    original_kernel = packed.get_per_token_cast_kernel_cuda
    musa_kernel = replace(original_kernel, target="musa")

    def get_per_token_cast_kernel(hidden, token_stride, in_config, out_config, **kwargs):
        kernel = musa_kernel if out_config.dtype in musa_formats else original_kernel
        return kernel(hidden, token_stride, in_config, out_config, **kwargs)

    entry = import_module("tile_kernels.quant.per_token_cast_kernel")
    entry.get_per_token_cast_kernel_cuda = get_per_token_cast_kernel


def import_tilekernels(module):
    result = import_module(module)
    torch_for_tilekernels = ModuleType("torch")
    torch_for_tilekernels.cuda = torch.musa
    torch_for_tilekernels.__getattr__ = partial(getattr, torch)
    for name in ("tile_kernels.config", "tile_kernels.quant.common"):
        import_module(name).torch = torch_for_tilekernels
    if module in ("tile_kernels", "tile_kernels.quant"):
        _per_token_cast_musa()
        from tileops.musa.compat import tilekernels_swiglu

        tilekernels_swiglu.install()
    return result
