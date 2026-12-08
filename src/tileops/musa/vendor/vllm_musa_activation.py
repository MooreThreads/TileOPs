"""Triton port of vLLM MUSA's stable-ABI clamped SiLU and multiply.

Source: MooreThreads/vllm-musa at 4191986845371897641aa04fdb98096d524f4b69,
third_party/vllm/csrc/activation_kernels.cu, registered as silu_and_mul_with_clamp.
"""

import triton
import triton.language as tl


@triton.jit
def _silu_and_mul_with_clamp(
    out, input, limit, alpha, beta, width: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    mask = col < width
    offset = row * (2 * width) + col
    dtype: tl.constexpr = input.dtype.element_ty
    gate = tl.load(input + offset, mask, 0).to(tl.float32)
    up = tl.load(input + offset + width, mask, 0).to(tl.float32)
    gate = tl.minimum(gate, limit).to(dtype).to(tl.float32)
    up = tl.clamp(up, -limit, limit)
    activated = (gate / (1.0 + tl.exp(-gate * alpha))).to(dtype).to(tl.float32)
    tl.store(out + row * width + col, activated * (up + beta), mask)


def silu_and_mul_with_clamp(out, input, limit, alpha, beta):
    block = 256
    width = out.shape[-1]
    _silu_and_mul_with_clamp[(out.numel() // width, triton.cdiv(width, block))](
        out, input, limit, alpha, beta, width, block
    )


class SiluAndMulWithClamp:
    def __init__(self, swiglu_limit):
        self.swiglu_limit = swiglu_limit
        self.op = silu_and_mul_with_clamp
