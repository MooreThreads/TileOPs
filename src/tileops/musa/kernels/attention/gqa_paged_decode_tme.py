import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.online_softmax import (
    finite_max_floor,
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E

_BLOCK_M = 32
_BLOCK_N = 64
_TME_LINE_BYTES = 256


def split_plan(q, k_pool, v_pool, lengths, table, page_size, arch, sm_count, scale):
    """Return panels per split for a page-aligned, underfilled decode grid."""
    batch, heads, dim = q.shape
    heads_kv = k_pool.shape[1]
    if (
        arch != 31
        or not 0 < scale * LOG2E <= torch.finfo(torch.float32).max
        or page_size % _BLOCK_N
        or heads // heads_kv > _BLOCK_M
        or dim * q.element_size() % _TME_LINE_BYTES
        or not (q.is_contiguous() and q.data_ptr() % 16 == 0)
        or k_pool.data_ptr() % _TME_LINE_BYTES
        or v_pool.data_ptr() % _TME_LINE_BYTES
        or lengths.dtype != torch.int32
        or table.dtype != torch.int32
    ):
        return 0
    capacity = table.shape[1] * page_size
    if max(capacity + _BLOCK_N, k_pool.shape[0]) >= 2**31:
        return 0
    panels = capacity // _BLOCK_N
    split_budget = sm_count // max(1, batch * heads_kv)
    if split_budget < 2 or panels < 2 * split_budget:
        return 0
    return tilelang.cdiv(panels, split_budget)


@tilelang.jit(out_idx=[], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def split_pages(batch, heads_kv, group, dim, pool_rows, pages, page_size, panels, scale, dtype):
    block_m, block_n, threads = _BLOCK_M, _BLOCK_N, 128
    heads = heads_kv * group
    splits = tilelang.cdiv(pages * page_size // block_n, panels)
    score_scale = scale * LOG2E
    floor = finite_max_floor(score_scale)
    softmax = make_online_softmax_with_mask_guard(score_scale, "float32", block_m, block_n)
    rescale = make_rescale(block_m, dim)

    @T.prim_func
    def partial(
        q: T.Tensor((batch, heads, dim), dtype),
        k: T.Tensor((pool_rows, heads_kv, dim), dtype),
        v: T.Tensor((pool_rows, heads_kv, dim), dtype),
        lengths: T.Tensor((batch,), "int32"),
        table: T.Tensor((batch, pages), "int32"),
        numerators: T.Tensor((batch, heads, splits, dim), "float32"),
        peaks: T.Tensor((batch, heads, splits), "float32"),
        masses: T.Tensor((batch, heads, splits), "float32"),
    ):
        with T.Kernel(splits, heads_kv, batch, threads=threads) as (split, head, request):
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
            ready = T.alloc_barrier(threads)
            for row, channel in T.Parallel(block_m, dim):
                qs[row, channel] = T.if_then_else(
                    row < group, q[request, head * group + row, channel], 0
                )
            T.clear(acc)
            T.clear(mass)
            T.fill(peak, floor)
            length = lengths[request]
            begin = split * panels
            count = T.max(0, T.min(panels, T.ceildiv(length, block_n) - begin))
            for panel in T.serial(count):
                start = (begin + panel) * block_n
                physical = table[request, start // page_size] * page_size + start % page_size
                if start + block_n <= length:
                    T.tma_copy(k[physical : physical + block_n, head, :], ks, barrier=ready)
                    T.tma_copy(v[physical : physical + block_n, head, :], vs, barrier=ready)
                    T.barrier_arrive(ready)
                    T.mbarrier_wait_parity(ready, panel % 2)
                else:
                    for row, channel in T.Parallel(block_n, dim):
                        ks[row, channel] = T.if_then_else(
                            start + row < length, k[physical + row, head, channel], 0
                        )
                        vs[row, channel] = T.if_then_else(
                            start + row < length, v[physical + row, head, channel], 0
                        )
                for row, column in T.Parallel(block_m, block_n):
                    scores[row, column] = T.if_then_else(
                        start + column < length, 0, -T.infinity("float32")
                    )
                T.gemm(qs, ks, scores, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                softmax(scores, peak, previous, alpha, panel_mass, mass)
                T.copy(scores, prob)
                rescale(acc, alpha)
                T.gemm(prob, vs, acc, policy=T.GemmWarpPolicy.FullRow)
            for row, channel in T.Parallel(block_m, dim):
                if row < group:
                    numerators[request, head * group + row, split, channel] = acc[row, channel]
            for row in T.Parallel(block_m):
                if row < group:
                    peaks[request, head * group + row, split] = peak[row]
                    masses[request, head * group + row, split] = mass[row]

    return partial


@tilelang.jit(out_idx=[-1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def merge_splits(batch, heads, dim, splits, scale, dtype):
    score_scale = scale * LOG2E
    floor = finite_max_floor(score_scale)

    @T.prim_func
    def merge(
        numerators: T.Tensor((batch, heads, splits, dim), "float32"),
        peaks: T.Tensor((batch, heads, splits), "float32"),
        masses: T.Tensor((batch, heads, splits), "float32"),
        output: T.Tensor((batch, heads, dim), dtype),
    ):
        with T.Kernel(heads, batch, threads=128) as (head, request):
            weights = T.alloc_shared((splits,), "float32")
            denom = T.alloc_shared((1,), "float32")
            if T.get_thread_binding() == 0:
                peak = T.alloc_var("float32", floor)
                mass = T.alloc_var("float32", 0)
                for split in T.serial(splits):
                    peak = T.max(peak, peaks[request, head, split])
                for split in T.serial(splits):
                    weight = T.exp2((peaks[request, head, split] - peak) * score_scale)
                    weights[split] = weight
                    mass += masses[request, head, split] * weight
                denom[0] = mass
            for channel in T.Parallel(dim):
                total = T.alloc_var("float32", 0)
                for split in T.serial(splits):
                    total += numerators[request, head, split, channel] * weights[split]
                output[request, head, channel] = T.if_then_else(denom[0] > 0, total / denom[0], 0)

    return merge


def decode_split(q, k_pool, v_pool, lengths, table, page_size, panels, scale, dtype):
    batch, heads, dim = q.shape
    pool_rows, heads_kv, _ = k_pool.shape
    pages = table.shape[1]
    splits = tilelang.cdiv(pages * page_size // _BLOCK_N, panels)
    numerators = q.new_empty((batch, heads, splits, dim), dtype=torch.float32)
    peaks = q.new_empty((batch, heads, splits), dtype=torch.float32)
    masses = torch.empty_like(peaks)
    partial = split_pages(
        batch, heads_kv, heads // heads_kv, dim, pool_rows, pages, page_size, panels, scale, dtype
    )
    partial(q, k_pool, v_pool, lengths, table, numerators, peaks, masses)
    return merge_splits(batch, heads, dim, splits, scale, dtype)(numerators, peaks, masses)
