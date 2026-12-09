"""MUSA sparse paged DSA with BF16 SQMMA and packed FP8 or BF16 row gathers."""

import functools

import tilelang
from tilelang.layout import make_sqmma_swizzled_layout
from tilelang.musa import language as T

from tileops._csrc import csrc_include
from tileops._kernels.attention.dsa.combine import _dsa_paged_combine
from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=32)
@tilelang.jit(target="musa")
def _dsa_paged_musa_combine(batch, seq_len, heads, split, sink):
    return _dsa_paged_combine(batch, seq_len, heads, split, sink, "bfloat16", False)


@functools.lru_cache(maxsize=32)
@tilelang.jit(
    out_idx=[6, 7],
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
def _dsa_paged_mma(
    *, batch, seq_len, heads, topk, page_size, sm_scale, split=1, fp8=True, rope=64, sink=False
):
    block_h, block_k, block_v = 64, 64, 256
    threads = 512
    latent = 512
    dim = latent + rope
    rope_cols = max(rope, 16)
    cache_width, cache_dtype = (656, "uint8") if fp8 else (dim, "bfloat16")
    scale = (dim**-0.5 if sm_scale is None else sm_scale) * LOG2E
    pages = T.dynamic("pages")
    width = T.dynamic("width")
    tiles_per_part = tilelang.cdiv(topk, split * block_k)
    keys_per_part = tiles_per_part * block_k
    reduce_slots = tilelang.math.next_power_of_2(keys_per_part)
    premap_rows = split > 1 and keys_per_part <= 1024
    softmax = make_online_softmax_with_mask_guard(1.0, "float32", block_h, block_k)
    rescale = make_rescale(block_h, block_v)
    output_dtype = "bfloat16" if split == 1 else "float32"
    fuse_left = fp8 and split == 1 and rope == 64

    @T.prim_func
    def kernel(
        Q: T.Tensor((batch * seq_len, heads, dim), "bfloat16"),
        Cache: T.Tensor((pages * page_size, cache_width), cache_dtype),
        Table: T.Tensor((batch, width), "int32"),
        Lengths: T.Tensor((batch,), "int32"),
        Indices: T.Tensor((batch * seq_len, topk), "int32"),
        Sink: T.Tensor((heads,), "float32"),
        Output: T.Tensor((split, batch * seq_len, heads, latent), output_dtype),
        Lse: T.Tensor((split, batch, heads, seq_len), "float32"),
    ):
        with T.Kernel(batch * seq_len, heads // block_h, split, threads=threads) as (
            token,
            head,
            part,
        ):
            q_latent = T.alloc_shared((block_h, latent), "bfloat16")
            q_rope = T.alloc_shared((block_h, rope_cols), "bfloat16")
            k_latent = T.alloc_shared((block_k, latent), "bfloat16")
            k_rope = T.alloc_shared((block_k, rope_cols), "bfloat16")
            value = T.alloc_shared((block_k, block_v), "bfloat16")
            prob = T.alloc_shared((block_h, block_k), "bfloat16")
            rows = T.alloc_shared((keys_per_part if premap_rows else block_k,), "int32")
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
            T.annotate_layout({k_latent: make_sqmma_swizzled_layout(k_latent)})
            if fuse_left:
                T.annotate_layout(
                    {value: make_sqmma_swizzled_layout(value, continuity=128, k_major=False)}
                )
            T.copy(
                Q[token, head * block_h : (head + 1) * block_h, :latent], q_latent, disable_tma=True
            )
            if rope:
                T.copy(
                    Q[token, head * block_h : (head + 1) * block_h, latent:],
                    q_rope,
                    disable_tma=True,
                )
            T.clear(acc_left)
            T.clear(acc_right)
            T.clear(total)
            T.fill(maximum, -T.infinity("float32"))
            length = Lengths[token // seq_len]
            if (length < topk) | (topk % (split * block_k) != 0):
                live_slots = T.alloc_fragment((reduce_slots,), "int32")
                last = T.alloc_fragment((1,), "int32")
                for slot in T.Parallel(reduce_slots):
                    index = part * keys_per_part + slot
                    pos = T.if_then_else(
                        (slot < keys_per_part) & (index < topk), Indices[token, index], -1
                    )
                    live_slots[slot] = T.if_then_else((pos >= 0) & (pos < length), slot + 1, 0)
                T.reduce_max(live_slots, last, dim=0)
                T.copy(last, count)
            elif lane_id == 0:
                count[0] = keys_per_part
            if premap_rows:
                for slot in T.Parallel(keys_per_part):
                    index = part * keys_per_part + slot
                    pos = T.if_then_else(index < topk, Indices[token, index], -1)
                    live = (pos >= 0) & (pos < length)
                    rows[slot] = T.if_then_else(
                        live,
                        Table[token // seq_len, pos // page_size] * page_size + pos % page_size,
                        -1,
                    )
            T.sync_threads()
            for step in T.serial(T.ceildiv(count[0], block_k)):
                row_base = step * block_k if premap_rows else 0
                if not premap_rows:
                    chunk = part * tiles_per_part + step
                    for key in T.Parallel(block_k):
                        index = chunk * block_k + key
                        pos = T.if_then_else(index < topk, Indices[token, index], -1)
                        live = (pos >= 0) & (pos < length)
                        rows[key] = T.if_then_else(
                            live,
                            Table[token // seq_len, pos // page_size] * page_size + pos % page_size,
                            -1,
                        )
                    T.sync_threads()
                if fp8:
                    row_key = lane_id // 8
                    pack_col = lane_id % 8 * 16
                    if fuse_left:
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
                    else:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "tileops::dsa_paged_gather_row_packs",
                                Cache.data,
                                rows[row_base + row_key],
                                pack_col,
                                T.address_of(k_latent[row_key, pack_col]),
                                T.address_of(k_latent[row_key, pack_col + 8]),
                                T.address_of(k_latent[row_key, pack_col + 128]),
                                T.address_of(k_rope[row_key, pack_col // 2]),
                            )
                        )
                else:
                    for key, col in T.Parallel(block_k, latent):
                        row = rows[row_base + key]
                        k_latent[key, col] = T.if_then_else(row >= 0, Cache[row, col], 0)
                    if rope:
                        for key, col in T.Parallel(block_k, rope):
                            row = rows[row_base + key]
                            k_rope[key, col] = T.if_then_else(row >= 0, Cache[row, latent + col], 0)
                T.sync_threads()
                T.gemm(
                    q_latent,
                    k_latent,
                    scores,
                    transpose_B=True,
                    clear_accum=True,
                    policy=T.GemmWarpPolicy.FullRow,
                    wg_wait=-1 if rope else 0,
                )
                if rope:
                    T.gemm(
                        q_rope, k_rope, scores, transpose_B=True, policy=T.GemmWarpPolicy.FullRow
                    )
                for query, key in T.Parallel(block_h, block_k):
                    scores[query, key] = T.if_then_else(
                        rows[row_base + key] >= 0,
                        scores[query, key] * scale,
                        -T.infinity("float32"),
                    )
                softmax(scores, maximum, previous, alpha, partial, total)
                T.copy(scores, prob)
                rescale(acc_left, alpha)
                rescale(acc_right, alpha)
                if not fuse_left:
                    T.copy(k_latent[:, :block_v], value)
                T.sync_threads()
                T.gemm(prob, value, acc_left, policy=T.GemmWarpPolicy.FullRow)
                T.sync_threads()
                T.copy(k_latent[:, block_v:], value)
                T.sync_threads()
                T.gemm(prob, value, acc_right, policy=T.GemmWarpPolicy.FullRow)
                T.sync_threads()
            for query, col in T.Parallel(block_h, block_v):
                sink_weight = (
                    T.if_then_else(
                        total[query] > 0,
                        T.exp2(Sink[head * block_h + query] * LOG2E - maximum[query]),
                        0.0,
                    )
                    if sink and split == 1
                    else 0.0
                )
                inv = T.if_then_else(total[query] > 0, 1 / (total[query] + sink_weight), 0.0)
                Output[part, token, head * block_h + query, col] = acc_left[query, col] * inv
                Output[part, token, head * block_h + query, col + block_v] = (
                    acc_right[query, col] * inv
                )
            for query in T.Parallel(block_h):
                Lse[part, token // seq_len, head * block_h + query, token % seq_len] = (
                    T.if_then_else(
                        total[query] > 0,
                        (T.log2(total[query]) + maximum[query]) / LOG2E,
                        -T.infinity("float32"),
                    )
                )

    return kernel
