"""Asymmetric W4A16 Triton core from vLLM v0.34.0, mixed_precision/triton_w4a16.py."""

from functools import partial

import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(
    activation,
    weights,
    scales,
    zeros,
    output,
    rows,
    cols,
    width,
    group_size: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    row_ids = tl.program_id(0) * block_m + tl.arange(0, block_m)
    col_ids = tl.program_id(1) * block_n + tl.arange(0, block_n)
    word_ids = tl.program_id(1) * (block_n // 8) + tl.arange(0, block_n // 8)
    shifts = (tl.arange(0, block_n) % 8) * 4
    accum = tl.zeros((block_m, block_n), dtype=tl.float32)
    for tile in range(tl.cdiv(width, block_k)):
        inner = tile * block_k + tl.arange(0, block_k)
        left = tl.load(
            activation + row_ids[:, None] * width + inner[None, :],
            (row_ids[:, None] < rows) & (inner[None, :] < width),
            other=0,
        )
        packed = tl.load(
            weights + inner[:, None] * (cols // 8) + word_ids[None, :],
            (inner[:, None] < width) & (word_ids[None, :] < cols // 8),
            other=0,
        )
        packed = tl.interleave(packed, packed)
        packed = tl.interleave(packed, packed)
        packed = tl.interleave(packed, packed)
        codes = (packed >> shifts[None, :]) & 0xF

        group = tile * block_k // group_size
        scale = tl.load(scales + group * cols + col_ids, col_ids < cols, other=1)
        zero = tl.load(zeros + group * (cols // 8) + word_ids, word_ids < cols // 8, other=0)
        zero = tl.interleave(zero, zero)
        zero = tl.interleave(zero, zero)
        zero = tl.interleave(zero, zero)
        zero = (zero >> shifts) & 0xF
        right = (codes - zero[None, :]).to(left.dtype) * scale[None, :]
        accum += tl.dot(left, right, out_dtype=tl.float32)

    tl.store(
        output + row_ids[:, None] * cols + col_ids[None, :],
        accum,
        (row_ids[:, None] < rows) & (col_ids[None, :] < cols),
    )


def _gemm(activation, weights, scales, zeros, *, group_size):
    rows, width = activation.shape
    cols = scales.shape[1]
    if rows <= 32:
        block_m, block_n = 32, 64
    elif rows <= 64:
        block_m, block_n = 64, 64
    else:
        block_m, block_n = 128, 128
    block_k = min(32, group_size)
    output = activation.new_empty((rows, cols))
    _gemm_kernel[(triton.cdiv(rows, block_m), triton.cdiv(cols, block_n))](
        activation,
        weights,
        scales,
        zeros,
        output,
        rows,
        cols,
        width,
        group_size,
        block_m,
        block_n,
        block_k,
    )
    return output


def prepare_w4a16(activation, weights, scales, zeros, group_size):
    """Convert adjacent-K byte packs to GPTQ's adjacent-N int32 packs before timing."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=activation.device)

    def pack_columns(values):
        words = values.T.contiguous().to(torch.int32).unflatten(-1, (-1, 8))
        return (words << shifts).sum(dim=-1, dtype=torch.int32)

    unpacked = torch.stack((weights & 0xF, weights >> 4), dim=-1).flatten(1)
    args = (activation, pack_columns(unpacked), scales.T.contiguous(), pack_columns(zeros))
    return partial(_gemm, group_size=group_size), args
