"""Triton ports of vLLM MUSA csrc/cache_kernels{,_fused}.cu cache writes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _convert(value, scale, scale_index, FP8: tl.constexpr):
    if FP8:
        value = tl.div_rn(value.to(tl.float32), tl.load(scale + scale_index))
        value = tl.clamp(value, -448.0, 448.0)
    return value


@triton.jit
def _reshape_cache(
    k,
    v,
    kc,
    vc,
    slots,
    ks,
    vs,
    KT: tl.constexpr,
    VT: tl.constexpr,
    KB: tl.constexpr,
    KP: tl.constexpr,
    KH: tl.constexpr,
    VB: tl.constexpr,
    VP: tl.constexpr,
    VH: tl.constexpr,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    FP8: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + token).to(tl.int64)
    if slot >= 0:
        item = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        head, col = item // DIM, item % DIM
        mask = head < HEADS
        page, offset = slot // PAGE, slot % PAGE
        key = tl.load(k + token * KT + item, mask, 0)
        value = tl.load(v + token * VT + item, mask, 0)
        tl.store(
            kc + page * KB + offset * KP + head * KH + col, _convert(key, ks, head % KS, FP8), mask
        )
        tl.store(
            vc + page * VB + offset * VP + head * VH + col,
            _convert(value, vs, head % VS, FP8),
            mask,
        )


def reshape_and_cache_flash(key, value, key_cache, value_cache, slots, dtype, k_scale, v_scale):
    heads, dim = key.shape[1:]
    block = 256
    _reshape_cache[(slots.numel(), triton.cdiv(heads * dim, block))](
        key,
        value,
        key_cache,
        value_cache,
        slots,
        k_scale,
        v_scale,
        key.stride(0),
        value.stride(0),
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        key_cache.shape[1],
        heads,
        dim,
        k_scale.numel(),
        v_scale.numel(),
        dtype != "auto",
        block,
    )


@triton.jit
def _rotate_pairs(tensor, base, pair, cos, sin, mask, HALF: tl.constexpr, NEOX: tl.constexpr):
    if NEOX:
        first, second = pair, HALF + pair
    else:
        first, second = 2 * pair, 2 * pair + 1
    dtype = tensor.dtype.element_ty
    x = tl.load(tensor + base + first, mask, 0).to(tl.float32)
    y = tl.load(tensor + base + second, mask, 0).to(tl.float32)
    xc, ys = (x * cos).to(dtype).to(tl.float32), (y * sin).to(dtype).to(tl.float32)
    yc, xs = (y * cos).to(dtype).to(tl.float32), (x * sin).to(dtype).to(tl.float32)
    left, right = (xc - ys).to(dtype), (yc + xs).to(dtype)
    tl.store(tensor + base + first, left, mask)
    tl.store(tensor + base + second, right, mask)
    return first, second, left, right


@triton.jit
def _concat_cache(
    latent,
    rope,
    cache,
    slots,
    scale,
    positions,
    query,
    rope_cache,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    LS: tl.constexpr,
    RS: tl.constexpr,
    CS_BLOCK: tl.constexpr,
    CS_PAGE: tl.constexpr,
    PAGE: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    HEADS: tl.constexpr,
    FP8: tl.constexpr,
    ROTATE: tl.constexpr,
    NEOX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + token).to(tl.int64)
    if slot >= 0:
        item = tl.arange(0, BLOCK)
        dst = cache + slot // PAGE * CS_BLOCK + slot % PAGE * CS_PAGE
        values = tl.load(latent + token * LS + item, item < LATENT, 0)
        tl.store(dst + item, _convert(values, scale, 0, FP8), item < LATENT)
        if ROTATE:
            position = tl.load(positions + token).to(tl.int64)
            half: tl.constexpr = ROPE // 2
            pair = item % half
            cos = tl.load(rope_cache + position * ROPE + pair).to(tl.float32)
            sin = tl.load(rope_cache + position * ROPE + half + pair).to(tl.float32)
            if HEADS:
                for head_block in range(tl.cdiv(HEADS * half, BLOCK)):
                    head = (head_block * BLOCK + item) // half
                    _rotate_pairs(
                        query, token * QT + head * QH, pair, cos, sin, head < HEADS, half, NEOX
                    )
            first, second, left, right = _rotate_pairs(
                rope, token * RS, pair, cos, sin, item < half, half, NEOX
            )
            tl.store(dst + LATENT + first, _convert(left, scale, 0, FP8), item < half)
            tl.store(dst + LATENT + second, _convert(right, scale, 0, FP8), item < half)
        else:
            values = tl.load(rope + token * RS + item, item < ROPE, 0)
            tl.store(dst + LATENT + item, _convert(values, scale, 0, FP8), item < ROPE)


def _concat(latent, rope, cache, slots, dtype, scale, positions, query, rope_cache, neox):
    cache = cache.view(torch.float8_e4m3fn) if cache.dtype == torch.uint8 else cache
    latent_dim, rope_dim = latent.shape[1], rope.shape[1]
    _concat_cache[(slots.numel(),)](
        latent,
        rope,
        cache,
        slots,
        scale,
        positions,
        query,
        rope_cache,
        latent_dim,
        rope_dim,
        latent.stride(0),
        rope.stride(0),
        cache.stride(0),
        cache.stride(1),
        cache.shape[1],
        *((0, 0, 0) if query is None else (*query.stride()[:2], query.shape[1])),
        dtype != "auto",
        positions is not None,
        neox,
        triton.next_power_of_2(max(latent_dim, rope_dim)),
    )


def concat_and_cache_mla(latent, rope, cache, slots, dtype, scale):
    _concat(latent, rope, cache, slots, dtype, scale, None, None, None, False)


def concat_and_cache_mla_rope_fused(
    positions, query, rope, latent, rope_cache, neox, slots, cache, dtype, scale
):
    _concat(latent, rope, cache, slots, dtype, scale, positions, query, rope_cache, neox)
