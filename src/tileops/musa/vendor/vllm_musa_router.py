"""Triton ports of the vLLM MUSA softmax, sigmoid and sqrt-softplus MoE router cores."""

import torch
import triton
import triton.language as tl


@triton.jit
def _topk(
    gating,
    bias,
    tokens,
    table,
    weights,
    indices,
    flattened,
    gating_stride: tl.constexpr,
    table_stride: tl.constexpr,
    rows: tl.constexpr,
    experts: tl.constexpr,
    k: tl.constexpr,
    scale: tl.constexpr,
    mode: tl.constexpr,
    renormalize: tl.constexpr,
    hashed: tl.constexpr,
    expert_block: tl.constexpr,
    output_block: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.arange(0, output_block)
    if hashed:
        token = tl.load(tokens + row).to(tl.int64)
        ids = tl.load(table + token * table_stride + column, column < k, 0).to(tl.int32)
        logits = tl.load(gating + row * gating_stride + ids, column < k, 0).to(tl.float32)
        value = tl.sqrt(tl.maximum(logits, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(logits))))
        value = tl.where((column < k) & (value == value), value, 0.0)
        denom = tl.sum(value, 0)
        value *= scale / tl.where(denom > 0.0, denom, 1.0)
    else:
        expert = tl.arange(0, expert_block)
        logits = tl.load(gating + row * gating_stride + expert, expert < experts, -float("inf"))
        logits = logits.to(tl.float32)
        if mode == "softmax":
            probabilities = tl.exp(logits - tl.max(logits, 0))
            value_all = probabilities / tl.sum(probabilities, 0)
        elif mode == "sigmoid":
            value_all = 1.0 / (1.0 + tl.exp(-logits))
        else:
            value_all = tl.sqrt(tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits))))
            value_all = tl.where(value_all == value_all, value_all, 0.0)
        score = value_all
        if bias is not None:
            score += tl.load(bias + expert, expert < experts, 0.0).to(tl.float32)
        score = tl.where(expert < experts, score, -float("inf"))
        ids = tl.full((output_block,), 0, tl.int32)
        value = tl.full((output_block,), 0, tl.float32)
        for rank in tl.static_range(k):
            best = tl.argmax(score, 0)
            selected = tl.sum(tl.where(expert == best, value_all, 0.0), 0)
            ids = tl.where(column == rank, best, ids)
            value = tl.where(column == rank, selected, value)
            score = tl.where(expert == best, -float("inf"), score)
        if renormalize:
            denom = tl.sum(value, 0)
            value /= tl.where(denom > 0.0, denom, 1.0)
        value *= scale
    tl.store(weights + row * k + column, value, column < k)
    tl.store(indices + row * k + column, ids, column < k)
    tl.store(flattened + row * k + column, column * rows + row, column < k)


def _run(gating, scoring, topk, renorm, indices_type, bias, tokens, table, scale):
    rows, experts = gating.shape
    weights = torch.empty((rows, topk), dtype=torch.float32, device=gating.device)
    indices = torch.empty_like(weights, dtype=indices_type or torch.int32)
    flattened = torch.empty_like(weights, dtype=torch.int32)
    _topk[(rows,)](
        gating,
        bias,
        tokens,
        table,
        weights,
        indices,
        flattened,
        gating.stride(0),
        table.stride(0) if table is not None else 0,
        rows,
        experts,
        topk,
        scale,
        scoring,
        renorm,
        table is not None,
        triton.next_power_of_2(experts),
        triton.next_power_of_2(topk),
        num_warps=4,
    )
    return weights, indices, flattened


def fused_topk(
    hidden_states, gating_output, topk, renormalize, indices_type=None, scoring_func="softmax"
):
    return _run(gating_output, scoring_func, topk, renormalize, indices_type, None, None, None, 1.0)


def fused_topk_bias(
    hidden_states,
    gating_output,
    scoring_func,
    e_score_correction_bias,
    topk,
    renormalize,
    indices_type=None,
    input_tokens=None,
    hash_indices_table=None,
    routed_scaling_factor=1.0,
):
    return _run(
        gating_output,
        scoring_func,
        topk,
        renormalize,
        indices_type,
        e_score_correction_bias,
        input_tokens,
        hash_indices_table,
        routed_scaling_factor,
    )[:2]
