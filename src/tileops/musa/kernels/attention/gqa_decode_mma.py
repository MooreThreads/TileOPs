"""Flash decode for one query row per (batch, KV head): split KV across blocks.

One block per (request, KV head) leaves the card idle on long KV: a single batch of
8192 keys at head_dim 256 ran 16 ms, with 128 serial KV chunks on one SM and nothing to
overlap them with. Slicing KV instead gives every split its own block; a second kernel
merges the partial softmax states with the usual ``exp2(max - max)`` weights.

The KV length stays a dynamic launch argument, but the K/V tensors are read through
plain (contiguous) views: addressing them with dynamic strides costs 35x here (the
vectorized descriptor needs static strides), while a dynamic length costs nothing.
"""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E

BLOCK_N = 64


@functools.lru_cache(maxsize=32)
def decode_mma(batch, heads_kv, group, dim, dtype, scale, seqlen, sm_count, smem_budget):
    block_m, block_n = (16 if group <= 16 else 32), BLOCK_N
    tiles = -(-group // block_m) * heads_kv * batch
    waves = 2 if group > block_m and tiles >= sm_count else 4
    target_splits = -(-waves * sm_count // tiles)
    splits = min(32, -(-seqlen // block_n), 1 << (target_splits - 1).bit_length())
    shared_fixed = block_m * (dim + block_n) * 2 + 256
    stages = min(2, max(1, (smem_budget - shared_fixed) // (4 * block_n * dim)))
    partial = _partial_kernel(
        batch, heads_kv, group, dim, dtype, scale, splits, block_m, block_n, stages
    )
    merge = _merge_kernel(batch, heads_kv, group, dim, dtype, splits)

    def run(q, k, v):
        k = k.contiguous()
        v = v.contiguous()
        acc = torch.empty(
            (splits, batch, heads_kv, group, dim), dtype=torch.float32, device=q.device
        )
        part_max = torch.empty(
            (splits, batch, heads_kv, group), dtype=torch.float32, device=q.device
        )
        part_sum = torch.empty_like(part_max)
        partial(q, k, v, acc, part_max, part_sum)
        return merge(acc, part_max, part_sum)

    return run


def _partial_kernel(batch, heads_kv, group, dim, dtype, scale, splits, block_m, block_n, stages):
    base2_scale = scale * LOG2E
    online_softmax = make_online_softmax_with_mask_guard(base2_scale, "float", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @tilelang.jit(
        out_idx=[],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        seqlen = T.dynamic("seqlen")
        qb, qs, qh, qd = T.dynamic("qb, qs, qh, qd")

        @T.prim_func
        def main(
            q: T.StridedTensor((batch, 1, heads_kv * group, dim), (qb, qs, qh, qd), dtype),
            k: T.Tensor((batch, seqlen, heads_kv, dim), dtype),
            v: T.Tensor((batch, seqlen, heads_kv, dim), dtype),
            acc: T.Tensor((splits, batch, heads_kv, group, dim), "float32"),
            part_max: T.Tensor((splits, batch, heads_kv, group), "float32"),
            part_sum: T.Tensor((splits, batch, heads_kv, group), "float32"),
        ):
            with T.Kernel(splits, T.ceildiv(group, block_m), heads_kv * batch, threads=128) as (
                split,
                tile,
                hb,
            ):
                request = hb // heads_kv
                head = hb % heads_kv
                q_shared = T.alloc_shared((block_m, dim), dtype)
                k_shared = T.alloc_shared((block_n, dim), dtype)
                v_shared = T.alloc_shared((block_n, dim), dtype)
                scores = T.alloc_fragment((block_m, block_n), "float32")
                probabilities = T.alloc_shared((block_m, block_n), dtype)
                accum = T.alloc_fragment((block_m, dim), "float32")
                scores_max = T.alloc_fragment((block_m,), "float32")
                scores_max_prev = T.alloc_fragment((block_m,), "float32")
                scores_scale = T.alloc_fragment((block_m,), "float32")
                scores_sum = T.alloc_fragment((block_m,), "float32")
                logsum = T.alloc_fragment((block_m,), "float32")
                for row, channel in T.Parallel(block_m, dim):
                    query = tile * block_m + row
                    q_shared[row, channel] = T.if_then_else(
                        query < group,
                        q[request, 0, head * group + query, channel],
                        T.cast(0, dtype),
                    )
                total_chunks = T.ceildiv(seqlen, block_n)
                first = split * total_chunks // splits
                stop = (split + 1) * total_chunks // splits
                T.clear(accum)
                T.clear(logsum)
                T.fill(scores_max, -T.infinity("float32"))
                for chunk in T.Pipelined(stop - first, num_stages=stages):
                    base = (first + chunk) * block_n
                    T.copy(k[request, base : base + block_n, head, :], k_shared)
                    T.copy(v[request, base : base + block_n, head, :], v_shared)
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                        clear_accum=True,
                    )
                    if base + block_n > seqlen:
                        for row, column in T.Parallel(block_m, block_n):
                            if base + column >= seqlen:
                                scores[row, column] = -T.infinity("float32")
                    online_softmax(
                        scores, scores_max, scores_max_prev, scores_scale, scores_sum, logsum
                    )
                    T.copy(scores, probabilities)
                    rescale(accum, scores_scale)
                    T.gemm(probabilities, v_shared, accum, policy=T.GemmWarpPolicy.FullRow)
                for row, channel in T.Parallel(block_m, dim):
                    if tile * block_m + row < group:
                        acc[split, request, head, tile * block_m + row, channel] = accum[
                            row, channel
                        ]
                for row in T.Parallel(block_m):
                    if tile * block_m + row < group:
                        # Base-2, like the exponentials above: the merge weights the slices with
                        # exp2 of these differences, so the scale has to be applied once here.
                        part_max[split, request, head, tile * block_m + row] = (
                            scores_max[row] * base2_scale
                        )
                        part_sum[split, request, head, tile * block_m + row] = logsum[row]

        return main

    return build()


def _merge_kernel(batch, heads_kv, group, dim, dtype, splits, elems_per_cta=1024):
    """Combine the per-slice softmax states, in base-2 logits like the partials."""
    rows_per_cta = elems_per_cta // dim
    total_rows = batch * heads_kv * group

    @tilelang.jit(
        out_idx=[3],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        @T.prim_func
        def main(
            acc: T.Tensor((splits, batch, heads_kv, group, dim), "float32"),
            part_max: T.Tensor((splits, batch, heads_kv, group), "float32"),
            part_sum: T.Tensor((splits, batch, heads_kv, group), "float32"),
            out: T.Tensor((batch, 1, heads_kv * group, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(total_rows, rows_per_cta), threads=256) as bx:
                weights = T.alloc_shared((splits, rows_per_cta), "float32")
                denominators = T.alloc_shared((rows_per_cta,), "float32")
                for local_row in T.Parallel(rows_per_cta):
                    row = bx * rows_per_cta + local_row
                    if row < total_rows:
                        request = row // (heads_kv * group)
                        hg = row % (heads_kv * group)
                        head = hg // group
                        group_row = hg % group
                        maximum = T.alloc_var("float32", -T.infinity("float32"))
                        for s in T.serial(splits):
                            maximum = T.max(maximum, part_max[s, request, head, group_row])
                        denominator = T.alloc_var("float32", 0.0)
                        for s in T.serial(splits):
                            weight = T.exp2(part_max[s, request, head, group_row] - maximum)
                            weights[s, local_row] = weight
                            denominator += part_sum[s, request, head, group_row] * weight
                        denominators[local_row] = denominator
                for local_row, channel in T.Parallel(rows_per_cta, dim):
                    row = bx * rows_per_cta + local_row
                    if row < total_rows:
                        request = row // (heads_kv * group)
                        hg = row % (heads_kv * group)
                        head = hg // group
                        group_row = hg % group
                        numerator = T.alloc_var("float32", 0.0)
                        for s in T.serial(splits):
                            numerator += (
                                acc[s, request, head, group_row, channel] * weights[s, local_row]
                            )
                        row_sum = denominators[local_row]
                        out[request, 0, hg, channel] = T.cast(
                            T.if_then_else(row_sum > 0, numerator / row_sum, 0), dtype
                        )

        return main

    return build()
