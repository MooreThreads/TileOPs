"""Triton port of vLLM MUSA's csrc/pos_encoding_kernels.cu rotary_embedding."""

import triton
import triton.language as tl


@triton.jit
def _rotate(tensor, base, item, half, cos, sin, mask, NEOX: tl.constexpr):
    if NEOX:
        first, second = item, item + half
    else:
        first, second = 2 * item, 2 * item + 1
    left = tl.load(tensor + base + first, mask, 0).to(tl.float32)
    right = tl.load(tensor + base + second, mask, 0).to(tl.float32)
    tl.store(tensor + base + first, left * cos - right * sin, mask)
    tl.store(tensor + base + second, right * cos + left * sin, mask)


@triton.jit
def _rotary_embedding(
    positions,
    query,
    key,
    cache,
    SEQ_LEN: tl.constexpr,
    Q_BATCH: tl.constexpr,
    Q_TOKEN: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_HEADS: tl.constexpr,
    K_BATCH: tl.constexpr,
    K_TOKEN: tl.constexpr,
    K_HEAD: tl.constexpr,
    K_HEADS: tl.constexpr,
    HALF: tl.constexpr,
    NEOX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    lane = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    head, item = lane // HALF, lane % HALF
    index = tl.load(positions + token).to(tl.int64)
    cos = tl.load(cache + index * (2 * HALF) + item).to(tl.float32)
    sin = tl.load(cache + index * (2 * HALF) + HALF + item).to(tl.float32)
    batch, sequence = token // SEQ_LEN, token % SEQ_LEN
    q_base = batch * Q_BATCH + sequence * Q_TOKEN + head * Q_HEAD
    _rotate(query, q_base, item, HALF, cos, sin, head < Q_HEADS, NEOX)
    if K_HEADS:
        k_base = batch * K_BATCH + sequence * K_TOKEN + head * K_HEAD
        _rotate(key, k_base, item, HALF, cos, sin, head < K_HEADS, NEOX)


def rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox):
    def strides(tensor):
        if tensor is None:
            return (0, 0, 0, 0)
        batch = tensor.stride(0) if positions.ndim == 2 else 0
        token = tensor.stride(positions.ndim - 1)
        head = tensor.stride(-2) if tensor.ndim == positions.ndim + 2 else head_size
        return (batch, token, head, tensor.numel() // (positions.numel() * head_size))

    query_layout, key_layout = strides(query), strides(key)
    half = cos_sin_cache.shape[-1] // 2
    block = 256
    _rotary_embedding[(positions.numel(), triton.cdiv(query_layout[-1] * half, block))](
        positions.contiguous(),
        query,
        key,
        cos_sin_cache,
        positions.shape[-1],
        *query_layout,
        *key_layout,
        half,
        is_neox,
        block,
    )
