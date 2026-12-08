"""Large-M BF16 prefill with a single directly paged K/V slot."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.online_softmax import (
    finite_max_floor,
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops.musa.kernels.attention.gqa_paged_direct_tme import (
    can_use_direct_wide,
    direct_wide_scan,
)

_BLOCK_M = 128
_BLOCK_N = 64
_TME_LINE_BYTES = 256
_M256 = 256
_M256_CONSUMERS = 512
_M256_STAGES = 2


def can_use_long_tme(call, q, key, value, lengths, table, cu):
    """Use the wide-row tile only when there is enough Q work to fill it."""
    batch, pages = table.shape
    row_bytes = call.dim * q.element_size()
    shared = (_BLOCK_M + 2 * _BLOCK_N) * row_bytes + _BLOCK_M * _BLOCK_N * q.element_size()
    scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
    return (
        call.arch == 31
        and q.dtype == key.dtype == value.dtype == call.dtype == torch.bfloat16
        and not (
            call.uses_sliding_window
            or call.fuse_rope
            or call.has_sinks
            or call.softcap
            or call.return_lse
        )
        and batch > 0
        and pages > 0
        and q.shape[0] >= 2 * _BLOCK_M * batch
        and key.numel() > 0
        and key.shape == value.shape
        and row_bytes > 0
        and row_bytes % (2 * _TME_LINE_BYTES) == 0
        and shared + 4 * (batch + 1) + 4096 <= call.smem_budget
        and call.page_size >= _BLOCK_N
        and call.page_size % _BLOCK_N == 0
        and max(q.shape[0] + _BLOCK_M, pages * call.page_size + _BLOCK_N, key.shape[0]) < 2**31
        and 0 < scale * LOG2E <= torch.finfo(torch.float32).max
        and lengths.dtype == table.dtype == cu.dtype == torch.int32
        and all(tensor.is_contiguous() for tensor in (q, key, value, lengths, table, cu))
        and q.data_ptr() % 16 == 0
        and key.data_ptr() % _TME_LINE_BYTES == value.data_ptr() % _TME_LINE_BYTES == 0
    )


def can_use_m256_tme(call, q, key, value, lengths, table, cu):
    """Use the two-slot M256 schedule when its full query tile is available."""
    batch, pages = table.shape
    row_bytes = call.dim * q.element_size()
    shared = (_M256 + 2 * _M256_STAGES * _BLOCK_N) * row_bytes
    shared += _M256 * _BLOCK_N * q.element_size()
    scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
    return (
        call.arch == 31
        and q.dtype == key.dtype == value.dtype == call.dtype == torch.float16
        and not (
            call.uses_sliding_window
            or call.fuse_rope
            or call.has_sinks
            or call.softcap
            or call.return_lse
        )
        and batch > 0
        and pages > 0
        and q.shape[0] >= 2 * _M256 * batch
        and key.numel() > 0
        and call.page_size >= _BLOCK_N
        and call.page_size % _BLOCK_N == 0
        and row_bytes > 0
        and row_bytes % _TME_LINE_BYTES == 0
        and shared + 4096 <= call.smem_budget
        and key.shape == value.shape
        and max(q.shape[0] + _M256, pages * call.page_size + _BLOCK_N, key.shape[0]) < 2**31
        and 0 < scale * LOG2E <= torch.finfo(torch.float32).max
        and lengths.dtype == table.dtype == cu.dtype == torch.int32
        and all(tensor.is_contiguous() for tensor in (q, key, value, lengths, table, cu))
        and q.data_ptr() % 16 == 0
        and key.data_ptr() % _TME_LINE_BYTES == value.data_ptr() % _TME_LINE_BYTES == 0
    )


@tilelang.jit(out_idx=[-1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def long_scan(
    batch,
    total_q,
    heads_kv,
    group,
    dim,
    pool_rows,
    pages,
    page_size,
    causal,
    left,
    right,
    scale,
    dtype,
):
    block_m, block_n, threads = _BLOCK_M, _BLOCK_N, 256
    heads = heads_kv * group
    tiling = GroupTiling(batch, block_m)
    score_scale = scale * LOG2E
    floor = finite_max_floor(score_scale)
    softmax = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @T.prim_func
    def long_paged_attention(
        q: T.Tensor((total_q, heads, dim), dtype),
        key: T.Tensor((pool_rows, heads_kv, dim), dtype),
        value: T.Tensor((pool_rows, heads_kv, dim), dtype),
        lengths: T.Tensor((batch,), "int32"),
        table: T.Tensor((batch, pages), "int32"),
        cu: T.Tensor((batch + 1,), "int32"),
        out: T.Tensor((total_q, heads, dim), dtype),
    ):
        with T.Kernel(tiling.tile_upper_bound(total_q), heads, threads=threads) as (
            tile,
            query_head,
        ):
            head = query_head // group
            qs = T.alloc_shared((block_m, dim), dtype)
            ks = T.alloc_shared((block_n, dim), dtype)
            vs = T.alloc_shared((block_n, dim), dtype)
            prob = T.alloc_shared((block_m, block_n), dtype)
            scores = T.alloc_fragment((block_m, block_n), "float32")
            acc = T.alloc_fragment((block_m, dim), "float32")
            peak = T.alloc_fragment((block_m,), "float32")
            previous = T.alloc_fragment((block_m,), "float32")
            alpha = T.alloc_fragment((block_m,), "float32")
            panel_mass = T.alloc_fragment((block_m,), "float32")
            mass = T.alloc_fragment((block_m,), "float32")
            cumul = T.alloc_shared((batch + 1,), "int32")
            low = T.alloc_local((1,), "int32")
            high = T.alloc_local((1,), "int32")
            owner = T.alloc_local((1,), "int32")
            first = T.alloc_local((1,), "int32")
            ready = T.alloc_barrier(threads)
            tiling.cumsum_offsets(cu, cumul)
            if tile < cumul[batch]:
                tiling.decode(tile, cumul, low, high, owner, first)
                request = owner[0]
                row0 = first[0]
                query_start = cu[request]
                query_count = cu[request + 1] - query_start
                rows = query_count
                length = lengths[request]
                align = length - query_count
                for row, channel in T.Parallel(block_m, dim):
                    index = row0 + row
                    qs[row, channel] = T.if_then_else(
                        index < rows,
                        q[query_start + index, query_head, channel],
                        0,
                    )
                T.clear(acc)
                T.clear(mass)
                T.fill(peak, floor)
                first_panel = T.max(0, align + row0 - left) // block_n if left >= 0 else 0
                last_query = align + T.min(row0 + block_m - 1, rows - 1)
                if causal:
                    end = T.min(length, last_query + 1)
                elif right >= 0:
                    end = T.min(length, last_query + right + 1)
                else:
                    end = length
                for panel in T.serial(T.max(0, T.ceildiv(end, block_n) - first_panel)):
                    start = (first_panel + panel) * block_n
                    physical = table[request, start // page_size] * page_size + start % page_size
                    if start + block_n <= length:
                        T.tma_copy(key[physical : physical + block_n, head, :], ks, barrier=ready)
                        T.tma_copy(value[physical : physical + block_n, head, :], vs, barrier=ready)
                        T.barrier_arrive(ready)
                        T.barrier_wait(ready, panel % 2)
                    else:
                        for row, channel in T.Parallel(block_n, dim):
                            ks[row, channel] = T.if_then_else(
                                start + row < length, key[physical + row, head, channel], 0
                            )
                            vs[row, channel] = T.if_then_else(
                                start + row < length, value[physical + row, head, channel], 0
                            )
                    for row, column in T.Parallel(block_m, block_n):
                        position = align + row0 + row
                        valid = (row0 + row < rows) & (start + column < length)
                        if causal:
                            valid = valid & (start + column <= position)
                        elif right >= 0:
                            valid = valid & (start + column <= position + right)
                        if left >= 0:
                            valid = valid & (start + column >= position - left)
                        scores[row, column] = T.if_then_else(valid, 0, -T.infinity("float32"))
                    T.gemm(qs, ks, scores, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    softmax(scores, peak, previous, alpha, panel_mass, mass)
                    T.copy(scores, prob)
                    rescale(acc, alpha)
                    T.gemm(prob, vs, acc, policy=T.GemmWarpPolicy.FullRow)
                for row, channel in T.Parallel(block_m, dim):
                    index = row0 + row
                    if index < rows:
                        out[query_start + index, query_head, channel] = T.if_then_else(
                            mass[row] > 0, acc[row, channel] / mass[row], 0
                        )

    return long_paged_attention


def long_forward(call, q, key, value, lengths, table, cu, *, m256=False):
    batch, pages = table.shape
    dtype = "float16" if q.dtype == torch.float16 else "bfloat16"
    scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
    scan = direct_wide_scan if (m256 or can_use_direct_wide(call, q, batch)) else long_scan
    schedule = ((_M256, _M256_CONSUMERS, _M256_STAGES),) if m256 else ()
    kernel = scan(
        batch,
        q.shape[0],
        call.heads_kv,
        call.heads // call.heads_kv,
        call.dim,
        key.shape[0],
        pages,
        call.page_size,
        call.is_causal,
        call.window_size_left,
        call.window_size_right,
        scale,
        dtype,
        *schedule,
    )
    return kernel(q, key, value, lengths, table, cu)
