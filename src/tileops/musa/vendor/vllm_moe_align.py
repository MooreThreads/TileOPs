"""Count, padded prefix scan and scatter from vLLM v0.34.0 moe_align_sum_kernels.cu."""

import torch
import triton
import triton.language as tl


@triton.jit
def _count(routes, counts, size: tl.constexpr, experts: tl.constexpr, padded: tl.constexpr):
    route = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    expert = tl.load(routes + route, route < size, -1).to(tl.int32)
    histogram = tl.histogram(expert, padded, mask=route < size)
    slot = tl.arange(0, padded)
    tl.atomic_add(counts + slot, histogram, slot < experts, sem="relaxed")


@triton.jit
def _scan(
    counts, starts, total, experts: tl.constexpr, padded: tl.constexpr, alignment: tl.constexpr
):
    slot = tl.arange(0, padded)
    count = tl.load(counts + slot, slot < experts, 0)
    size = tl.cdiv(count, alignment) * alignment
    end = tl.cumsum(size, 0)
    tl.store(starts + slot, end - size, slot < experts)
    tl.store(total, tl.sum(size, 0))


@triton.jit
def _scatter(routes, starts, sorted_, size: tl.constexpr):
    route = tl.program_id(0) * 256 + tl.arange(0, 256)
    expert = tl.load(routes + route, route < size, -1).to(tl.int32)
    valid = (route < size) & (expert >= 0)
    rank = tl.atomic_add(starts + expert, 1, valid, sem="relaxed")
    tl.store(sorted_ + rank, route, valid)


@triton.jit
def _fill_experts(counts, starts, block_experts, alignment: tl.constexpr):
    expert = tl.program_id(0)
    size = tl.cdiv(tl.load(counts + expert), alignment)
    begin = tl.load(starts + expert) // alignment
    for chunk in range(tl.cdiv(size, 256)):
        offset = chunk * 256 + tl.arange(0, 256)
        tl.store(block_experts + begin + offset, expert, offset < size)


def moe_align_block_size(topk_ids, num_experts, block_size, sorted_ids, expert_ids, num_post_pad):
    size = topk_ids.numel()
    counts = torch.zeros(num_experts, dtype=torch.int32, device=topk_ids.device)
    starts = torch.empty_like(counts)
    padded = triton.next_power_of_2(num_experts)
    sorted_ids.fill_(size)
    expert_ids.fill_(-1)
    if size:
        _count[(triton.cdiv(size, 1024),)](topk_ids, counts, size, num_experts, padded)
    _scan[(1,)](counts, starts, num_post_pad, num_experts, padded, block_size)
    _fill_experts[(num_experts,)](counts, starts, expert_ids, block_size)
    if size:
        _scatter[(triton.cdiv(size, 256),)](topk_ids, starts, sorted_ids, size)
