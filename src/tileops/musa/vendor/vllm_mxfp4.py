"""Plain-layout BF16 × MXFP4 specialization of vLLM's pinned Triton matmul_ogs."""

from itertools import accumulate, pairwise

import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_ogs_mxfp4(
    activation,
    weights,
    weight_scale,
    tiles,
    out,
    COLS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(0) * 3
    start = tl.load(tiles + tile)
    end = tl.load(tiles + tile + 1)
    expert = tl.load(tiles + tile + 2).to(tl.int64)
    rows = start + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_packed_k = tl.arange(0, BLOCK_K // 2)
    offs_scale_k = tl.arange(0, BLOCK_K // 32)

    act_ptrs = activation + rows[:, None].to(tl.int64) * WIDTH + offs_k[None, :]
    weight_ptrs = weights + (expert * COLS + cols[None, :]) * (WIDTH // 2) + offs_packed_k[:, None]
    scale_ptrs = (
        weight_scale + (expert * COLS + cols[:, None]) * (WIDTH // 32) + offs_scale_k[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for remaining in range(WIDTH, 0, -BLOCK_K):
        act = tl.load(act_ptrs, (rows[:, None] < end) & (offs_k[None, :] < remaining), 0)
        weight = tl.load(
            weight_ptrs, (cols[None, :] < COLS) & (offs_packed_k[:, None] * 2 < remaining), 0
        )
        scales = tl.load(
            scale_ptrs, (cols[:, None] < COLS) & (offs_scale_k[None, :] * 32 < remaining), 127
        )
        acc = tl.dot_scaled(
            act, None, "bf16", weight, scales, "e2m1", acc=acc, fast_math=True, rhs_k_pack=True
        )
        act_ptrs += BLOCK_K
        weight_ptrs += BLOCK_K // 2
        scale_ptrs += BLOCK_K // 32

    out_ptrs = out + rows[:, None].to(tl.int64) * COLS + cols[None, :]
    tl.store(out_ptrs, acc, (rows[:, None] < end) & (cols[None, :] < COLS))


def prepare_matmul_ogs(activation, activation_scale, weights, weight_scale, runs):
    _, cols, packed_width = weights.shape
    width = packed_width * 2
    shape = (*activation.shape[:-1], cols)
    scales = activation_scale.float().to(torch.bfloat16).repeat_interleave(128, -1)
    activation = (activation.to(torch.bfloat16) * scales).reshape(-1, width).contiguous()
    weights = weights.view(torch.uint8).contiguous()
    weight_scale = weight_scale.view(torch.uint8).contiguous()

    block_m, block_n, block_k = 32, 64, 128
    blocks = [
        (first, min(first + block_m, end), expert)
        for expert, (start, end) in enumerate(pairwise(accumulate(runs, initial=0)))
        for first in range(start, end, block_m)
    ]
    tiles = torch.tensor(blocks, dtype=torch.int32, device=activation.device)

    def run():
        out = torch.empty(shape, dtype=torch.bfloat16, device=activation.device)
        _matmul_ogs_mxfp4[(len(blocks), triton.cdiv(cols, block_n))](
            activation, weights, weight_scale, tiles, out, cols, width, block_m, block_n, block_k
        )
        return out

    return run
