"""Unquantized expert projection path of vLLM v0.34.0 fused_moe.py."""

from enum import Enum

import torch
import triton
import triton.language as tl
from triton.language.extra.musa import libdevice

from tileops.musa.vendor.vllm_moe_align import moe_align_block_size


class MoEActivation(str, Enum):
    SILU = "silu"
    GELU = "gelu"
    SWIGLUOAI = "swigluoai"


def biased_moe_quant_config(gate_up_bias, down_bias):
    return gate_up_bias, down_bias


@triton.jit
def _project(
    a,
    b,
    c,
    bias,
    weights,
    routes,
    experts,
    total,
    N: tl.constexpr,
    K: tl.constexpr,
    VALID: tl.constexpr,
    BATCH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    grids_n = tl.cdiv(N, BN)
    tiles = tl.num_programs(0) // grids_n
    group_span = grids_n * GROUP
    first = pid // group_span * GROUP
    group_size = tl.minimum(tiles - first, GROUP)
    row_tile = first + (pid % group_span) % group_size
    col_tile = (pid % group_span) // group_size
    if row_tile * BM >= tl.load(total):
        return
    row = tl.arange(0, BM)
    if routes is not None:
        route = tl.load(routes + row_tile * BM + row).to(tl.int64)
    else:
        route = tl.where(row == 0, row_tile, VALID).to(tl.int64)
    output_col = col_tile * BN + tl.arange(0, BN)
    weight_col = (output_col % N).to(tl.int64)
    expert = tl.load(experts + row_tile).to(tl.int64)
    reduction = tl.arange(0, BK)
    ap = a + route[:, None] // BATCH * K + reduction[None, :]
    bp = b + (expert * N + weight_col[None, :]) * K + reduction[:, None]
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for step in range(tl.cdiv(K, BK)):
        remaining = reduction < K - step * BK
        aa = tl.load(ap, (route[:, None] < VALID) & remaining[None, :], 0)
        bb = tl.load(bp, remaining[:, None], 0)
        acc += tl.dot(aa, bb)
        ap += BK
        bp += BK
    if bias is not None:
        acc += tl.load(bias + expert * N + weight_col).to(tl.float32)[None, :]
    if weights is not None:
        acc *= tl.load(weights + route, route < VALID, 0).to(tl.float32)[:, None]
    tl.store(
        c + route[:, None] * N + output_col[None, :],
        acc,
        (route[:, None] < VALID) & (output_col[None, :] < N),
    )


@triton.jit
def _activate(gate_up, activated, size: tl.constexpr, width: tl.constexpr, mode: tl.constexpr):
    item = tl.program_id(0) * 256 + tl.arange(0, 256)
    row, col = item // width, item % width
    if mode == "swigluoai":
        gate_index, up_index = 2 * col, 2 * col + 1
    else:
        gate_index, up_index = col, col + width
    gate = tl.load(gate_up + row * (2 * width) + gate_index, item < size, 0).to(tl.float32)
    up = tl.load(gate_up + row * (2 * width) + up_index, item < size, 0).to(tl.float32)
    if mode == "swigluoai":
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0) + 1.0
        value = gate / (1.0 + tl.exp(-1.702 * gate))
    else:
        if mode == "silu":
            value = gate / (1.0 + tl.exp(-gate))
        else:
            value = 0.5 * gate * (1.0 + libdevice.erf(gate * 0.7071067811865476))
        value = value.to(gate_up.dtype.element_ty).to(tl.float32)
    tl.store(activated + item, value * up, item < size)


def fused_experts(hidden_states, w1, w2, topk_weights, topk_ids, *, activation, quant_config=None):
    tokens, top_k = topk_ids.shape
    num_experts, gate_width, _ = w1.shape
    valid = tokens * top_k
    block_m = 16 if tokens <= 32 else 32 if tokens <= 96 else 64 if tokens <= 512 else 128
    block_n = 64 if tokens <= 64 else 128
    block_k = 128 if tokens <= 64 else 64
    group = 16 if tokens // num_experts > 128 else 1
    total = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    if valid * 4 <= num_experts:
        routes = None
        experts = topk_ids.reshape(-1)
        total.fill_(valid * block_m)
    else:
        capacity = valid + num_experts * (block_m - 1)
        routes = torch.empty(capacity, dtype=torch.int32, device=topk_ids.device)
        experts = torch.empty(
            triton.cdiv(capacity, block_m),
            dtype=torch.int32,
            device=topk_ids.device,
        )
        moe_align_block_size(topk_ids, num_experts, block_m, routes, experts, total)
    gate_up = hidden_states.new_empty((valid, gate_width))
    activated = hidden_states.new_empty((valid, gate_width // 2))
    output = hidden_states.new_empty((valid, w2.shape[1]))
    biases = (None, None) if quant_config is None else quant_config

    def project(a, b, c, bias, weights, sharing):
        _, width, reduction = b.shape
        _project[(experts.numel() * triton.cdiv(width, block_n),)](
            a,
            b,
            c,
            bias,
            weights,
            routes,
            experts,
            total,
            width,
            reduction,
            valid,
            sharing,
            block_m,
            block_n,
            block_k,
            group,
            num_warps=4 if tokens <= 128 else 8,
        )

    project(hidden_states, w1, gate_up, biases[0], None, top_k)
    _activate[(triton.cdiv(activated.numel(), 256),)](
        gate_up, activated, activated.numel(), activated.shape[1], activation.value
    )
    project(activated, w2, output, biases[1], topk_weights, 1)
    return output.view(tokens, top_k, output.shape[1]).sum(dim=1)
