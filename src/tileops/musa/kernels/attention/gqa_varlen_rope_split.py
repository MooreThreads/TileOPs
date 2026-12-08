"""Split the KV scan for sparse packed queries, then merge the FP32 softmax states."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.attention.varlen_rope import make_varlen_query_rope
from tileops._kernels.constants import LOG2E
from tileops.musa.kernels.attention.gqa_decode_mma import BLOCK_N, _merge_kernel


def rope_split_plan(call, q, k):
    if (
        call.arch != 31
        or call.is_fp8
        or q.dtype != call.dtype
        or not call.fuse_rope
        or not call.is_causal
        or call.has_sinks
        or call.softcap
        or call.uses_sliding_window
        or call.dim % 64
        or (call.sm_scale is not None and call.sm_scale <= 0)
    ):
        return 0
    group = call.heads // call.heads_kv
    block_m = 16 if group <= 16 else 32
    queries = q.shape[0]
    tiles = queries * call.heads_kv * (-(-group // block_m))
    if not tiles or tiles >= 2 * call.sm_count:
        return 0
    target = -(-4 * call.sm_count // tiles)
    splits = min(32, 1 << (target - 1).bit_length())
    shared = ((block_m + 4 * BLOCK_N) * call.dim + block_m * BLOCK_N) * q.element_size() + 256
    if shared > call.smem_budget or k.shape[0] < call.batch * splits * 2 * BLOCK_N:
        return 0
    return splits


@functools.lru_cache(maxsize=32)
def _partial(
    batch, queries, heads_kv, group, dim, dtype, scale, splits, positions, rotary_dim, layout
):
    block_m, block_n = (16 if group <= 16 else 32), BLOCK_N
    score_scale = scale * LOG2E
    online = make_online_softmax_with_mask_guard(score_scale, "float", block_m, block_n)
    rescale = make_rescale(block_m, dim)
    rotate = make_varlen_query_rope(
        block_m, rotary_dim, layout, positions, dtype, positions=1, split_reads=True
    )

    @tilelang.jit(
        out_idx=[],
        target="musa",
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )
    def build():
        total_kv = T.dynamic("total_kv")
        stats = (splits, queries, heads_kv, group)

        @T.prim_func
        def main(
            q: T.Tensor((queries, heads_kv * group, dim), dtype),
            k: T.Tensor((total_kv, heads_kv, dim), dtype),
            v: T.Tensor((total_kv, heads_kv, dim), dtype),
            cu_q: T.Tensor((batch + 1,), "int32"),
            cu_kv: T.Tensor((batch + 1,), "int32"),
            cos: T.Tensor((positions, rotary_dim // 2), dtype),
            sin: T.Tensor((positions, rotary_dim // 2), dtype),
            acc: T.Tensor((*stats, dim), "float32"),
            part_peak: T.Tensor(stats, "float32"),
            part_sum: T.Tensor(stats, "float32"),
        ):
            with T.Kernel(splits, T.ceildiv(group, block_m), heads_kv * queries, threads=128) as (
                split,
                tile,
                work,
            ):
                token, head = work // heads_kv, work % heads_kv
                request = T.alloc_var("int32", 0)
                for index in T.serial(1, batch):
                    if token >= cu_q[index]:
                        request = index
                kv_base = cu_kv[request]
                length = cu_kv[request + 1] - kv_base
                position = length - (cu_q[request + 1] - token)
                end = T.max(position + 1, 0)
                panels = T.ceildiv(end, block_n)
                first = split * panels // splits
                stop = (split + 1) * panels // splits
                query = T.alloc_shared((block_m, dim), dtype)
                key = T.alloc_shared((block_n, dim), dtype)
                value = T.alloc_shared((block_n, dim), dtype)
                probs = T.alloc_shared((block_m, block_n), dtype)
                scores = T.alloc_fragment((block_m, block_n), "float32")
                output = T.alloc_fragment((block_m, dim), "float32")
                peak = T.alloc_fragment((block_m,), "float32")
                previous = T.alloc_fragment((block_m,), "float32")
                factor = T.alloc_fragment((block_m,), "float32")
                mass = T.alloc_fragment((block_m,), "float32")
                total = T.alloc_fragment((block_m,), "float32")
                for row, channel in T.Parallel(block_m, dim):
                    head_in_group = tile * block_m + row
                    query[row, channel] = T.if_then_else(
                        head_in_group < group,
                        q[token, head * group + head_in_group, channel],
                        0,
                    )
                rotate(query, cos, sin, position)
                T.clear(output)
                T.clear(total)
                T.fill(peak, -T.infinity("float32"))
                for chunk in T.Pipelined(stop - first, num_stages=2):
                    start = (first + chunk) * block_n
                    offset = kv_base + start
                    if start + block_n <= end:
                        T.copy(k[offset : offset + block_n, head, :], key)
                        T.copy(v[offset : offset + block_n, head, :], value)
                    else:
                        for row, channel in T.Parallel(block_n, dim):
                            valid = start + row < end
                            key[row, channel] = T.if_then_else(
                                valid, k[offset + row, head, channel], 0
                            )
                            value[row, channel] = T.if_then_else(
                                valid, v[offset + row, head, channel], 0
                            )
                    T.gemm(
                        query,
                        key,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for row, column in T.Parallel(block_m, block_n):
                        scores[row, column] = T.if_then_else(
                            start + column < end,
                            scores[row, column],
                            -T.infinity("float32"),
                        )
                    online(scores, peak, previous, factor, mass, total)
                    T.copy(scores, probs)
                    rescale(output, factor)
                    T.gemm(probs, value, output, policy=T.GemmWarpPolicy.FullRow)
                for row, channel in T.Parallel(block_m, dim):
                    index = tile * block_m + row
                    if index < group:
                        acc[split, token, head, index, channel] = output[row, channel]
                for row in T.Parallel(block_m):
                    index = tile * block_m + row
                    if index < group:
                        part_peak[split, token, head, index] = T.if_then_else(
                            stop > first,
                            peak[row] * score_scale,
                            -1e30,
                        )
                        part_sum[split, token, head, index] = total[row]

        return main

    return build()


def rope_split_decode(call, q, k, v, cu_q, cu_kv, cos, sin, splits):
    queries, heads, dim = q.shape
    group = heads // call.heads_kv
    dtype = str(q.dtype).removeprefix("torch.")
    scale = dim**-0.5 if call.sm_scale is None else call.sm_scale
    partial = _partial(
        call.batch,
        queries,
        call.heads_kv,
        group,
        dim,
        dtype,
        scale,
        splits,
        call.max_position,
        call.rotary_dim,
        call.rope_layout,
    )
    merge = _merge_kernel(queries, call.heads_kv, group, dim, dtype, splits)
    stats = (splits, queries, call.heads_kv, group)
    acc = torch.empty((*stats, dim), dtype=torch.float32, device=q.device)
    peak = torch.empty(stats, dtype=torch.float32, device=q.device)
    total = torch.empty_like(peak)
    partial(q, k, v, cu_q, cu_kv, cos, sin, acc, peak, total)
    return merge(acc, peak, total).squeeze(1)
