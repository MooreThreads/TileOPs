"""Triton port of the symmetric vLLM MUSA scaled INT8 kernels.

Source: MooreThreads/vllm-musa at 4191986845371897641aa04fdb98096d524f4b69,
third_party/vllm/csrc/quantization/w8a8/int8/scaled_quant.cu.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.musa import libdevice


@triton.jit
def _quantize(out, input, scale, dynamic: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    offset = row.to(tl.int64) * width + col
    mask = col < width
    values = tl.load(input + offset, mask, 0).to(tl.float32)
    if dynamic:
        amax = tl.max(tl.where(values == values, tl.abs(values), 0.0), axis=0)
        tl.store(scale + row, tl.div_rn(amax, 127.0))
        values *= tl.where(amax == 0.0, 0.0, tl.div_rn(127.0, amax))
    else:
        values = tl.div_rn(values, tl.load(scale))
    quantized = libdevice.rint(tl.clamp(values, -128.0, 127.0))
    tl.store(out + offset, quantized, mask)


def scaled_int8_quant(input, scale=None):
    input = input.contiguous()
    width = input.shape[-1]
    rows = input.numel() // width
    out = torch.empty_like(input, dtype=torch.int8)
    dynamic = scale is None
    if dynamic:
        scale = torch.empty((rows, 1), dtype=torch.float32, device=input.device)
    _quantize[(rows,)](out, input, scale, dynamic, width, triton.next_power_of_2(width))
    return out, scale, None
