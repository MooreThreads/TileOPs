import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.online_softmax import (
    finite_max_floor,
    make_apply_softcap,
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling

_BLOCK_M = 32
_BLOCK_N = 64
_TME_LINE_BYTES = 256


def can_use_window_tme(call, q, key, value, lengths, table, cu):
    """Select direct paged loads for small-query windows or short FP16 full-context calls."""
    dim = call.dim
    batch, pages = table.shape
    capacity = pages * call.page_size
    left, right = call.window_size_left, call.window_size_right
    windowed = left >= 0 or (right >= 0 and not call.is_causal)
    short_full_context = (
        left == right == -1
        and q.dtype == torch.float16
        and q.shape[0] <= batch
        and not call.return_lse
        and key.numel() > 0
        and key.shape == value.shape
    )
    small_page_scan = (
        short_full_context
        and not call.softcap
        and _BLOCK_N // 4 <= call.page_size < _BLOCK_N
        and _BLOCK_N % call.page_size == 0
    )
    base_ctas = batch * call.heads_kv
    packed_half_wave = (
        short_full_context
        and not call.softcap
        and call.page_size % _BLOCK_N == 0
        and call.heads >= call.heads_kv * (_BLOCK_M // 2)
        and 2 * base_ctas >= call.sm_count
    )
    if (
        call.arch != 31
        or call.fuse_rope
        or call.has_sinks
        or (call.softcap and not short_full_context)
        or not (windowed or short_full_context)
        or q.dtype not in (torch.float16, torch.bfloat16)
        or not q.dtype == key.dtype == value.dtype == call.dtype
        or not lengths.dtype == table.dtype == cu.dtype == torch.int32
        or not all(tensor.is_contiguous() for tensor in (q, key, value, lengths, table, cu))
        or q.data_ptr() % 16
        or key.data_ptr() % _TME_LINE_BYTES
        or value.data_ptr() % _TME_LINE_BYTES
        or (call.page_size % _BLOCK_N and not small_page_scan)
        or dim * q.element_size() % _TME_LINE_BYTES
        or dim > 256
        or max(capacity + max(0, left, right) + _BLOCK_N, key.shape[0]) >= 2**31
    ):
        return False
    scale = call.sm_scale if call.sm_scale is not None else dim**-0.5
    float32 = torch.finfo(torch.float32)
    if call.softcap and not (
        float32.tiny <= call.softcap <= float32.max
        and float32.tiny <= scale / call.softcap <= float32.max
    ):
        return False
    shared = ((_BLOCK_M + 2 * _BLOCK_N) * dim + _BLOCK_M * _BLOCK_N) * q.element_size()
    return (
        0 < scale * LOG2E <= float32.max
        and shared + 4 * (batch + 1) + 4096 <= call.smem_budget
        and capacity > _BLOCK_N
        and call.heads > call.heads_kv
        and (base_ctas >= call.sm_count or packed_half_wave)
        and 0 < q.shape[0] * call.heads < 2 * _BLOCK_M * call.sm_count
    )


@tilelang.jit(out_idx=[-1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def window_scan(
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
    softcap=0.0,
):
    small_pages = page_size < _BLOCK_N
    narrow_m = _BLOCK_M // 2
    block_m, block_n, threads = (
        narrow_m if small_pages and group <= narrow_m else _BLOCK_M,
        _BLOCK_N,
        128,
    )
    heads = heads_kv * group
    tiling = GroupTiling(batch, block_m, rows_per_offset=group)
    score_scale = LOG2E if softcap else scale * LOG2E
    floor = finite_max_floor(score_scale)
    softmax = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    apply_softcap = (
        make_apply_softcap(scale, softcap, "float32", block_m, block_n) if softcap else None
    )
    rescale = make_rescale(block_m, dim)
    grid_x = heads_kv if small_pages else tiling.tile_upper_bound(total_q * group)
    grid_y = batch if small_pages else heads_kv

    @T.prim_func
    def window_attention(
        q: T.Tensor((total_q, heads, dim), dtype),
        key: T.Tensor((pool_rows, heads_kv, dim), dtype),
        value: T.Tensor((pool_rows, heads_kv, dim), dtype),
        lengths: T.Tensor((batch,), "int32"),
        table: T.Tensor((batch, pages), "int32"),
        cu: T.Tensor((batch + 1,), "int32"),
        out: T.Tensor((total_q, heads, dim), dtype),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (axis_x, axis_y):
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
            if not small_pages:
                tiling.cumsum_offsets(cu, cumul)
            if small_pages or axis_x < cumul[batch]:
                if small_pages:
                    request = axis_y
                    head = axis_x
                else:
                    tiling.decode(axis_x, cumul, low, high, owner, first)
                    request = owner[0]
                    head = axis_y
                query_start = cu[request]
                query_count = cu[request + 1] - query_start
                rows = query_count * group
                row_tiles = T.ceildiv(rows, block_m) if small_pages else 1
                for row_tile in T.serial(row_tiles):
                    row0 = row_tile * block_m if small_pages else first[0]
                    length = lengths[request]
                    align = length - query_count
                    for row, channel in T.Parallel(block_m, dim):
                        index = row0 + row
                        qs[row, channel] = T.if_then_else(
                            index < rows,
                            q[query_start + index // group, head * group + index % group, channel],
                            0,
                        )
                    T.clear(acc)
                    T.clear(mass)
                    T.fill(peak, floor)
                    first_panel = (
                        T.max(0, align + row0 // group - left) // block_n if left >= 0 else 0
                    )
                    last_query = align + T.min(row0 + block_m - 1, rows - 1) // group
                    if causal:
                        end = T.min(length, last_query + 1)
                    elif right >= 0:
                        end = T.min(length, last_query + right + 1)
                    else:
                        end = length
                    for panel in T.serial(T.max(0, T.ceildiv(end, block_n) - first_panel)):
                        start = (first_panel + panel) * block_n
                        if page_size < block_n:
                            for row, channel in T.Parallel(block_n, dim):
                                token = start + row
                                physical = (
                                    table[request, token // page_size] * page_size
                                    + token % page_size
                                )
                                ks[row, channel] = T.if_then_else(
                                    token < length, key[physical, head, channel], 0
                                )
                                vs[row, channel] = T.if_then_else(
                                    token < length, value[physical, head, channel], 0
                                )
                        else:
                            physical = (
                                table[request, start // page_size] * page_size + start % page_size
                            )
                            if start + block_n <= length:
                                T.tma_copy(
                                    key[physical : physical + block_n, head, :], ks, barrier=ready
                                )
                                T.tma_copy(
                                    value[physical : physical + block_n, head, :], vs, barrier=ready
                                )
                                T.barrier_arrive(ready)
                                T.barrier_wait(ready, panel % 2)
                            else:
                                for row, channel in T.Parallel(block_n, dim):
                                    ks[row, channel] = T.if_then_else(
                                        start + row < length, key[physical + row, head, channel], 0
                                    )
                                    vs[row, channel] = T.if_then_else(
                                        start + row < length,
                                        value[physical + row, head, channel],
                                        0,
                                    )
                        for row, column in T.Parallel(block_m, block_n):
                            position = align + (row0 + row) // group
                            valid = (row0 + row < rows) & (start + column < length)
                            if causal:
                                valid = valid & (start + column <= position)
                            elif right >= 0:
                                valid = valid & (start + column <= position + right)
                            if left >= 0:
                                valid = valid & (start + column >= position - left)
                            scores[row, column] = T.if_then_else(valid, 0, -T.infinity("float32"))
                        T.gemm(qs, ks, scores, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                        if softcap:
                            apply_softcap(scores)
                        softmax(scores, peak, previous, alpha, panel_mass, mass)
                        T.copy(scores, prob)
                        rescale(acc, alpha)
                        T.gemm(prob, vs, acc, policy=T.GemmWarpPolicy.FullRow)
                    for row, channel in T.Parallel(block_m, dim):
                        index = row0 + row
                        if index < rows:
                            out[
                                query_start + index // group, head * group + index % group, channel
                            ] = T.if_then_else(mass[row] > 0, acc[row, channel] / mass[row], 0)

    return window_attention


def window_forward(call, q, key, value, lengths, table, cu):
    batch, pages = table.shape
    dtype = "float16" if q.dtype == torch.float16 else "bfloat16"
    scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
    kernel = window_scan(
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
        call.softcap or 0.0,
    )
    return kernel(q, key, value, lengths, table, cu)
