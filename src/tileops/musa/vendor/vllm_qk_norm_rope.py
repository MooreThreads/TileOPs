"""Triton port of vLLM v0.34.0's ``fusedQKNormRopeKernel`` (Apache-2.0).

Source: ``csrc/fused_qknorm_rope_kernel.cu``, adapted upstream from TensorRT-LLM.
Unlike ``vllm/kernels/helion/ops/fused_qk_norm_rope.py``, the CUDA base kernel
keeps weighted RMSNorm and RoPE in FP32 until the final Q/K store. This port
does not implement CUDA's multi-head-per-warp dispatch or partial NeoX.
"""

import torch
import triton
import triton.language as tl

_HEAD_WIDTH = 128


@triton.jit
def _fused_qk_norm_rope(
    qkv,
    q_weight,
    k_weight,
    cache,
    positions,
    query_heads: tl.constexpr,
    qk_heads: tl.constexpr,
    row_width: tl.constexpr,
    head_width: tl.constexpr,
    rotary_width: tl.constexpr,
    eps: tl.constexpr,
    neox: tl.constexpr,
):
    unit = tl.program_id(0)
    token, head = unit // qk_heads, unit % qk_heads
    column = tl.arange(0, head_width)
    address = qkv + token.to(tl.int64) * row_width + head * head_width + column
    values = tl.load(address).to(tl.float32)
    even, odd = tl.split(tl.reshape(values, (32, 2, 2)))
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    squares = first * first + second * second + third * third + fourth * fourth
    rms_rcp = tl.rsqrt(tl.sum(squares, 0) * (1.0 / head_width) + eps)
    weight = tl.load(tl.where(head < query_heads, q_weight, k_weight) + column).to(tl.float32)
    normalized = values * (rms_rcp * weight)

    half: tl.constexpr = rotary_width // 2
    position = tl.load(positions + token)
    if neox:
        frequency = column % half
        paired = tl.gather(normalized, column ^ half, axis=0)
        paired = tl.where(column < half, -paired, paired)
    else:
        frequency = column // 2
        paired = tl.gather(normalized, column ^ 1, axis=0)
    cos = tl.load(cache + position * rotary_width + frequency, column < rotary_width, 0)
    sin = tl.load(cache + position * rotary_width + half + frequency, column < rotary_width, 0)
    cos, sin = cos.to(tl.float32), sin.to(tl.float32)
    if neox:
        rotated = normalized * cos + paired * sin
    else:
        rotated = tl.where(
            column % 2 == 0, normalized * cos - paired * sin, paired * sin + normalized * cos
        )
    result = tl.where(column < rotary_width, rotated, normalized)
    tl.store(address, result.to(qkv.dtype.element_ty, fp_downcast_rounding="rtne"))


def _supports_layout(qkv, cache, head_width, neox):
    if head_width != _HEAD_WIDTH or cache.ndim != 2:
        return False
    rotary_width = cache.shape[1]
    return (
        qkv.dtype in (torch.float16, torch.bfloat16)
        and cache.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 0 < rotary_width <= head_width
        and rotary_width % 4 == 0
        and (not neox or rotary_width == head_width)
    )


def supports(op, inputs):
    qkv, q_weight, _, cache, _ = inputs
    return (
        not op.zero_centered
        and op.mrope_section is None
        and _supports_layout(qkv, cache, q_weight.numel(), op.rope_layout == "neox")
    )


def fused_qk_norm_rope(
    qkv,
    num_heads_q,
    num_heads_k,
    num_heads_v,
    head_dim,
    eps,
    q_weight,
    k_weight,
    cos_sin_cache,
    is_neox,
    position_ids,
    forced_token_heads_per_warp=-1,
):
    """Mutate only the packed Q and K heads. Position IDs must index valid cache rows."""
    if forced_token_heads_per_warp not in (-1, 1):
        raise ValueError("only the vLLM base algorithm is ported")
    qk_heads = num_heads_q + num_heads_k
    row_width = (qk_heads + num_heads_v) * head_dim
    _fused_qk_norm_rope[(qkv.shape[0] * qk_heads,)](
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        position_ids,
        num_heads_q,
        qk_heads,
        row_width,
        head_dim,
        cos_sin_cache.shape[1],
        eps,
        is_neox,
        num_warps=1,
    )
