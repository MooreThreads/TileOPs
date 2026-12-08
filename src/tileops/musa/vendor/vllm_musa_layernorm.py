"""Triton ports of vLLM MUSA stable-ABI RMSNorm kernels.

Source: MooreThreads/vllm-musa at 4191986845371897641aa04fdb98096d524f4b69,
third_party/vllm/csrc/layernorm_kernels.cu and
csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu
with its layernorm_utils.cuh and quant_conversions.cuh helpers.
"""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra.musa import libdevice


@triton.jit
def _rms_norm(out, input, residual, weight, eps, width: tl.constexpr, block: tl.constexpr):
    col = tl.arange(0, block)
    offset = tl.program_id(0) * width + col
    mask = col < width
    x = tl.load(input + offset, mask, 0).to(tl.float32)
    if residual is not None:
        r = tl.load(residual + offset, mask, 0).to(tl.float32)
        summed = (x + r).to(residual.dtype.element_ty)
        tl.store(residual + offset, summed, mask)
        x = summed.to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    weight_value = tl.load(weight + col, mask, 0).to(tl.float32)
    tl.store(out + offset, x * inv_rms * weight_value, mask)


@triton.jit
def _rms_norm_dynamic_per_token_quant(
    output,
    input,
    weight,
    scales,
    eps,
    scale_ub,
    residual,
    width: tl.constexpr,
    block: tl.constexpr,
    int8: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    offset = row * width + col
    mask = col < width
    x = tl.load(input + offset, mask, 0).to(tl.float32)
    if residual is not None:
        x += tl.load(residual + offset, mask, 0).to(tl.float32)
        tl.store(residual + offset, x, mask)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    dtype: tl.constexpr = input.dtype.element_ty
    weighted = (x * inv_rms).to(dtype).to(tl.float32)
    weighted *= tl.load(weight + col, mask, 0).to(tl.float32)
    weighted = weighted.to(dtype).to(tl.float32)
    amax = tl.max(tl.where(mask & (weighted == weighted), tl.abs(weighted), 0.0), axis=0)
    if scale_ub is not None:
        amax = tl.minimum(amax, tl.load(scale_ub))
    if int8:
        scale = tl.maximum(tl.div_rn(amax, 127.0), 1.1920928955078125e-7)
        values = weighted * tl.div_rn(1.0, scale)
        values = tl.where(values == values, values, 0.0)
        codes = libdevice.rint(tl.clamp(values, -128.0, 127.0))
    else:
        scale = tl.maximum(tl.div_rn(amax, 448.0), 1.0 / (448.0 * 512.0))
        values = tl.div_rn(weighted, scale)
        values = tl.where(values == values, values, 448.0)
        codes = tl.clamp(values, -448.0, 448.0)
    tl.store(output + offset, codes, mask)
    tl.store(scales + row, scale)


def _launch_rms_norm(out, input, residual, weight, epsilon):
    width = input.shape[-1]
    _rms_norm[(input.numel() // width,)](
        out,
        input,
        residual,
        weight,
        epsilon,
        width,
        triton.next_power_of_2(width),
        num_warps=8,
    )


def rms_norm(out, input, weight, epsilon):
    _launch_rms_norm(out, input, None, weight, epsilon)


def fused_add_rms_norm(input, residual, weight, epsilon):
    _launch_rms_norm(input, input, residual, weight, epsilon)


def rms_norm_dynamic_per_token_quant(output, input, weight, scale, epsilon, scale_ub, residual):
    width = input.shape[-1]
    _rms_norm_dynamic_per_token_quant[(input.numel() // width,)](
        output,
        input,
        weight,
        scale,
        epsilon,
        scale_ub,
        residual,
        width,
        triton.next_power_of_2(width),
        output.dtype == torch.int8,
        num_warps=8,
    )


@cache
def register_quant_op():
    library = torch.library.Library("_C", "FRAGMENT")
    library.define(
        "rms_norm_dynamic_per_token_quant(Tensor(a!) result, Tensor input, Tensor weight, "
        "Tensor(b!) scale, float epsilon, Tensor? scale_ub, Tensor(c!)? residual) -> ()"
    )
    library.impl(
        "rms_norm_dynamic_per_token_quant", rms_norm_dynamic_per_token_quant, "PrivateUse1"
    )
    return library
