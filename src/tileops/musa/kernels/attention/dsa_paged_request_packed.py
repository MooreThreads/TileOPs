"""MUSA DSA with fixed-query workers over contiguous request K64 intervals."""

import functools

import tilelang
from tilelang.layout import make_sqmma_swizzled_layout
from tilelang.musa import language as T

from tileops._csrc import csrc_include
from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E


def request_packed_workers(batch, seq_len, heads, topk, split, sm_count):
    groups = seq_len * (heads // 64)
    workers = sm_count // groups
    if split == 1 or not 0 < workers <= batch or topk // split > 1024:
        return 0
    tiles = topk // 64
    waves = (batch * groups * split + sm_count - 1) // sm_count
    worst_packed = (batch * tiles + workers - 1) // workers
    return workers if worst_packed < waves * (tiles // split) else 0


@functools.lru_cache(maxsize=32)
@tilelang.jit(
    out_idx=[5, 6],
    pass_configs={
        "tl.enable_fast_math": True,
        "tl.disable_safe_memory_legalize": True,
        "tl.disable_thread_storage_sync": True,
        "tl.disable_index_type_promotion": True,
        "tl.enable_musa_burst": True,
        "tl.enable_reduce_burst": True,
    },
    compile_flags=[
        "-fno-strict-aliasing",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
        "-mllvm",
        "-mtgpu-combine-fop-instr=1",
        *csrc_include("dsa_paged_gather.h", backend="musa"),
    ],
)
def request_packed(*, batch, seq_len, heads, topk, page_size, sm_scale, split, workers):
    block_h, block_k, block_v = 64, 64, 256
    threads = 512
    latent, rope, row_bytes = 512, 64, 656
    dim = latent + rope
    scale = (dim**-0.5 if sm_scale is None else sm_scale) * LOG2E
    pages = T.dynamic("pages")
    width = T.dynamic("width")
    keys_per_part = topk // split
    # Keep the Q/K/V tiles intact, but stage fewer row indices per window.
    # A 1024-index window overflows MP31's shared-memory limit once MCC's
    # 4 KiB static call area and the reduction workspace are included.
    row_slots = min(keys_per_part, 256)
    window_tiles = row_slots // block_k
    tile_count = topk // block_k
    span = batch * tile_count
    head_groups = heads // block_h
    late_scale = scale > 0.0
    softmax = make_online_softmax_with_mask_guard(
        scale if late_scale else 1.0, "float32", block_h, block_k
    )
    rescale = make_rescale(block_h, block_v)

    @T.prim_func
    def kernel(
        Q: T.Tensor((batch * seq_len, heads, dim), "bfloat16"),
        Cache: T.Tensor((pages * page_size, row_bytes), "uint8"),
        Table: T.Tensor((batch, width), "int32"),
        Lengths: T.Tensor((batch,), "int32"),
        Indices: T.Tensor((batch * seq_len, topk), "int32"),
        Output: T.Tensor((split, batch * seq_len, heads, latent), "float32"),
        Lse: T.Tensor((split, batch, heads, seq_len), "float32"),
    ):
        with T.Kernel(seq_len * head_groups, 1, workers, threads=threads) as (group, _, work):
            q_latent = T.alloc_shared((block_h, latent), "bfloat16")
            q_rope = T.alloc_shared((block_h, rope), "bfloat16")
            k_latent = T.alloc_shared((block_k, latent), "bfloat16")
            value_right = T.alias_buffer(k_latent, (block_k, latent))
            k_rope = T.alloc_shared((block_k, rope), "bfloat16")
            value = T.alloc_shared((block_k, block_v), "bfloat16")
            prob = T.alloc_shared((block_h, block_k), "bfloat16")
            rows = T.alloc_shared((row_slots,), "int32")
            scores = T.alloc_fragment((block_h, block_k), "float32")
            acc_left = T.alloc_fragment((block_h, block_v), "float32")
            acc_right = T.alloc_fragment((block_h, block_v), "float32")
            maximum = T.alloc_fragment((block_h,), "float32")
            previous = T.alloc_fragment((block_h,), "float32")
            alpha = T.alloc_fragment((block_h,), "float32")
            partial = T.alloc_fragment((block_h,), "float32")
            total = T.alloc_fragment((block_h,), "float32")
            lane_id = T.get_thread_binding()
            count = T.alloc_shared((1,), "int32")
            T.annotate_layout(
                {
                    k_latent: make_sqmma_swizzled_layout(k_latent),
                    value: make_sqmma_swizzled_layout(value, continuity=64, k_major=False),
                }
            )
            qstep = group // head_groups
            head = group % head_groups
            begin = work * span // workers
            end = (work + 1) * span // workers
            for request in T.serial(begin // tile_count, T.ceildiv(end, tile_count)):
                token = request * seq_len + qstep
                lo = T.max(begin - request * tile_count, 0)
                hi = T.min(end - request * tile_count, tile_count)
                part = T.if_then_else(lo == 0, 0, 1)
                length = Lengths[request]
                T.copy(
                    Q[token, head * block_h : (head + 1) * block_h, :latent],
                    q_latent,
                    force_async_copy=True,
                )
                T.copy(
                    Q[token, head * block_h : (head + 1) * block_h, latent:],
                    q_rope,
                    force_async_copy=True,
                )
                T.async_copy_commit_group(0)
                T.async_copy_wait_group(0)
                T.clear(acc_left)
                T.clear(acc_right)
                T.clear(total)
                T.fill(maximum, -T.infinity("float32"))
                for window in T.serial(T.ceildiv(hi - lo, window_tiles)):
                    window_begin = lo + window * window_tiles
                    num_tiles = T.min(window_tiles, hi - window_begin)
                    for slot in T.Parallel(row_slots):
                        if slot < num_tiles * block_k:
                            pos = Indices[token, window_begin * block_k + slot]
                            rows[slot] = T.if_then_else(
                                (pos >= 0) & (pos < length),
                                Table[request, pos // page_size] * page_size + pos % page_size,
                                -1,
                            )
                    if length < topk:
                        live_slots = T.alloc_fragment((row_slots,), "int32")
                        last = T.alloc_fragment((1,), "int32")
                        for slot in T.Parallel(row_slots):
                            live_slots[slot] = 0
                            if slot < num_tiles * block_k:
                                pos = Indices[token, window_begin * block_k + slot]
                                live_slots[slot] = T.if_then_else(
                                    (pos >= 0) & (pos < length), slot + 1, 0
                                )
                        T.reduce_max(live_slots, last, dim=0)
                        T.copy(last, count)
                    elif lane_id == 0:
                        count[0] = num_tiles * block_k
                    T.sync_threads()
                    for step in T.serial(T.ceildiv(count[0], block_k)):
                        row_base = step * block_k
                        row_key = lane_id // 8
                        pack_col = lane_id % 8 * 16
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "tileops::dsa_paged_gather_and_stage_value",
                                Cache.data,
                                rows[row_base + row_key],
                                pack_col,
                                T.address_of(k_latent[row_key, pack_col]),
                                T.address_of(k_latent[row_key, pack_col + 8]),
                                T.address_of(k_latent[row_key, pack_col + 128]),
                                T.address_of(k_rope[row_key, pack_col // 2]),
                                T.address_of(value[row_key, pack_col]),
                                T.address_of(value[row_key, pack_col + 128]),
                            )
                        )
                        T.sync_threads()
                        T.gemm(
                            q_latent,
                            k_latent,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            wg_wait=-1,
                        )
                        T.gemm(
                            q_rope,
                            k_rope,
                            scores,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for query, key in T.Parallel(block_h, block_k):
                            scores[query, key] = T.if_then_else(
                                rows[row_base + key] >= 0,
                                scores[query, key] if late_scale else scores[query, key] * scale,
                                -T.infinity("float32"),
                            )
                        softmax(scores, maximum, previous, alpha, partial, total)
                        T.copy(scores, prob)
                        rescale(acc_left, alpha)
                        rescale(acc_right, alpha)
                        T.sync_threads()
                        T.gemm(prob, value, acc_left, policy=T.GemmWarpPolicy.FullRow, wg_wait=-1)
                        T.evaluate(
                            T.call_extern("void", "tileops::dsa_paged_stage_right", k_latent.data)
                        )
                        T.wait_wgmma(0)
                        T.sync_threads()
                        T.annotate_layout(
                            {
                                value_right: make_sqmma_swizzled_layout(
                                    value_right, continuity=64, k_major=False
                                )
                            },
                            allow_reannotation=True,
                        )
                        T.gemm(
                            prob,
                            value_right[:, :block_v],
                            acc_right,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.sync_threads()
                    T.sync_threads()
                for query, col in T.Parallel(block_h, block_v):
                    inv = T.if_then_else(total[query] > 0, 1 / total[query], 0.0)
                    Output[part, token, head * block_h + query, col] = acc_left[query, col] * inv
                    Output[part, token, head * block_h + query, col + block_v] = (
                        acc_right[query, col] * inv
                    )
                for query in T.Parallel(block_h):
                    Lse[part, request, head * block_h + query, qstep] = T.if_then_else(
                        total[query] > 0,
                        (
                            T.log2(total[query])
                            + (maximum[query] * scale if late_scale else maximum[query])
                        )
                        / LOG2E,
                        -T.infinity("float32"),
                    )
                if lo == 0:
                    first_empty = T.if_then_else(hi == tile_count, 1, 2)
                    for empty_part in T.serial(first_empty, split):
                        for query, col in T.Parallel(block_h, block_v):
                            Output[empty_part, token, head * block_h + query, col] = 0
                            Output[empty_part, token, head * block_h + query, col + block_v] = 0
                        for query in T.Parallel(block_h):
                            Lse[empty_part, request, head * block_h + query, qstep] = -T.infinity(
                                "float32"
                            )

    return kernel
