"""Grouped permutation and finalizeMoeRoutingKernel from upstream vLLM v0.34.0."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpermute(out, permuted, weights, inverse, width: tl.constexpr, top_k: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0, tl.float32)
    for rank in tl.static_range(top_k):
        route = token * top_k + rank
        row = tl.load(inverse + route).to(tl.int64)
        scale = tl.load(weights + route).to(tl.float32)
        value = tl.load(permuted + row * width + col, col < width, 0).to(tl.float32)
        acc += value * scale
    tl.store(out + token.to(tl.int64) * width + col, acc, col < width)


def moe_permute(hidden_states, a1q_scale, topk_ids, n_expert):
    top_k = topk_ids.shape[1]
    sorted_experts, sorted_rows = topk_ids.flatten().to(torch.int32).sort(stable=True)
    rows = hidden_states.index_select(0, sorted_rows // top_k)
    expert_ids = torch.arange(n_expert + 1, dtype=torch.int32, device=topk_ids.device)
    offsets = torch.searchsorted(sorted_experts, expert_ids)
    permuted = sorted_rows.to(torch.int32)
    inverse = torch.empty_like(permuted)
    indices = torch.arange(permuted.numel(), dtype=torch.int32, device=topk_ids.device)
    inverse.scatter_(0, sorted_rows, indices)
    if a1q_scale is not None and a1q_scale.ndim > 1:
        a1q_scale = a1q_scale.index_select(0, sorted_rows // top_k)
    return rows, a1q_scale, offsets, inverse, permuted


def moe_unpermute(out, permuted_hidden_states, topk_weights, inv_permuted_idx):
    tokens, top_k = topk_weights.shape
    width = permuted_hidden_states.shape[1]
    _unpermute[(tokens, triton.cdiv(width, 256))](
        out, permuted_hidden_states, topk_weights, inv_permuted_idx, width, top_k
    )
