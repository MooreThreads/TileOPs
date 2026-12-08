"""MP31 causal GQA backward with key ownership and FP32 gradient reduction."""

import functools

import tilelang
import tilelang.language as T
import torch
from tilelang.layout import make_sqmma_swizzled_layout

from tileops._csrc import csrc_include
from tileops._kernels.attention.gqa.bwd import _flashattn_bwd_preprocess_kernel
from tileops._kernels.constants import LOG2E

KEY_ROWS = 128
SHARED_BYTES = 192 * 1024


@functools.lru_cache(maxsize=16)
def key_owner(batch, seq, heads, heads_kv, dtype):
    query_rows, key_rows, width = 64, KEY_ROWS, 128
    depth_step = width // 2
    scale = width**-0.5
    head_group = heads // heads_kv
    kv_output_dtype = dtype if head_group == 1 else "float32"
    vector_dtype = f"{dtype}x4"
    query_layout = T.Fragment(
        (query_rows, width),
        forward_thread_fn=lambda row, channel: row % 32 * 16 + channel // 8,
        forward_index_fn=lambda row, channel: row // 32 * 8 + channel % 8,
    )
    score_layout = T.Fragment(
        (query_rows, key_rows),
        forward_thread_fn=lambda row, col: col // 64 * 256
        + row // 32 * 128
        + row % 16 * 8
        + col % 8,
        forward_index_fn=lambda row, col: row % 32 // 16 * 8 + col % 64 // 8,
    )

    @tilelang.jit(
        out_idx=[],
        pass_configs={
            "tl.disable_tma_lower": head_group != 1,
            "tl.enable_async_copy": False,
            "tl.disable_thread_storage_sync": True,
            "tl.disable_warp_specialized": True,
            "tl.enable_musa_burst": True,
        },
        compile_flags=["-O3", *csrc_include("mla_dkv_store.h", backend="musa")]
        if head_group == 1
        else ["-O3"],
    )
    def build():
        shape = batch, seq, heads, width
        kv_shape = batch, seq, heads_kv, width
        kv_output_shape = (
            kv_shape if head_group == 1 else (batch, heads_kv, seq // key_rows, key_rows * width)
        )
        stats_shape = batch, heads, seq
        dq_shape = batch, heads, seq, width

        @T.prim_func
        def main(
            q: T.Tensor(shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            do: T.Tensor(shape, dtype),
            lse: T.Tensor(stats_shape, "float32"),
            delta: T.Tensor(stats_shape, "float32"),
            dq: T.Tensor(dq_shape, "float32"),
            dk: T.Tensor(kv_output_shape, kv_output_dtype),
            dv: T.Tensor(kv_output_shape, kv_output_dtype),
        ):
            with T.Kernel(seq // key_rows, heads, batch, threads=512) as (tile, head, bid):
                T.use_swizzle(4)
                qs = T.alloc_shared((query_rows, width), dtype)
                dos = T.alloc_shared((query_rows, depth_step if head_group == 1 else width), dtype)
                dos_last = (
                    T.alloc_shared((query_rows, depth_step), dtype) if head_group == 1 else None
                )
                qg = T.alloc_shared((query_rows, width), dtype)
                dog = T.alloc_shared((query_rows, width), dtype)
                ks = T.alloc_shared((key_rows, width), dtype)
                kg = T.alloc_shared((key_rows, width), dtype)
                vs = T.alloc_shared((key_rows, depth_step if head_group == 1 else width), dtype)
                vs_last = T.alloc_shared((key_rows, depth_step), dtype) if head_group == 1 else None
                value_ready = T.alloc_barrier(1) if head_group == 1 else None
                ds_t = T.alloc_shared((key_rows, query_rows), dtype)
                prob_t = T.alloc_shared((key_rows, query_rows), dtype)
                score = T.alloc_fragment((query_rows, key_rows), "float32")
                dp = T.alloc_fragment((query_rows, key_rows), "float32")
                ds_values = T.alloc_fragment((query_rows, key_rows), dtype)
                prob_values = T.alloc_fragment((query_rows, key_rows), dtype)
                grad_q = T.alloc_fragment((query_rows, width), "float32")
                grad_k = T.alloc_fragment((key_rows, width), "float32")
                grad_v = T.alloc_fragment((key_rows, width), "float32")
                ls = T.alloc_fragment((query_rows,), "float32")
                delta_rows = T.alloc_local((2,), "float32")
                next_q = T.alloc_fragment((query_rows, width), dtype)
                next_do = T.alloc_fragment((query_rows, width), dtype)
                converted = T.alloc_local((8,), dtype) if head_group == 1 else None
                packet = T.alloc_local((4,), "float32")
                prob_packet = T.alloc_local((4,), "float32")
                ds_packet = T.alloc_local((4,), dtype)
                cast_prob = T.alloc_local((4,), dtype)
                T.annotate_layout(
                    {
                        next_q: query_layout,
                        next_do: query_layout,
                        score: score_layout,
                        dp: score_layout,
                        ds_values: score_layout,
                        prob_values: score_layout,
                    }
                )
                lane = T.get_thread_binding()
                key_start = tile * key_rows
                head_kv = head // head_group
                if head_group == 1:
                    T.annotate_layout(
                        {
                            vs: make_sqmma_swizzled_layout(vs),
                            vs_last: make_sqmma_swizzled_layout(vs_last),
                        }
                    )
                    if lane == 0:
                        T.tma_copy(
                            v[bid, key_start : key_start + key_rows, head_kv, :depth_step],
                            vs,
                            barrier=value_ready,
                        )
                        T.tma_copy(
                            v[bid, key_start : key_start + key_rows, head_kv, depth_step:],
                            vs_last,
                            barrier=value_ready,
                        )
                        T.barrier_arrive(value_ready)
                for row, channel in T.Parallel(key_rows, width):
                    key = k[bid, key_start + row, head_kv, channel]
                    ks[row, channel] = key
                    kg[row, channel] = key
                    if head_group != 1:
                        vs[row, channel] = v[bid, key_start + row, head_kv, channel]
                T.clear(grad_k)
                T.clear(grad_v)
                for row, channel in T.Parallel(query_rows, width):
                    next_q[row, channel] = q[bid, key_start + row, head, channel]
                    next_do[row, channel] = do[bid, key_start + row, head, channel]
                if head_group == 1:
                    T.barrier_wait(value_ready, 0)
                for panel in T.serial(key_start // query_rows, seq // query_rows):
                    start = panel * query_rows
                    for row, channel in T.Parallel(query_rows, width):
                        query = next_q[row, channel]
                        grad = next_do[row, channel]
                        qs[row, channel] = query
                        qg[row, channel] = query
                        if head_group == 1:
                            if channel < depth_step:
                                dos[row, channel] = grad
                            else:
                                dos_last[row, channel - depth_step] = grad
                        else:
                            dos[row, channel] = grad
                        dog[row, channel] = grad
                    if head_group == 1:
                        T.sync_threads()
                        T.gemm(qs, ks, score, transpose_B=True, clear_accum=True, wg_wait=-1)
                    T.copy(lse[bid, head, start : start + query_rows], ls)
                    for half in T.unroll(2):
                        stat_row = lane // 128 % 2 * 32 + lane % 128 // 8 + half * 16
                        delta_rows[half] = delta[bid, head, start + stat_row]
                    if head_group == 1:
                        T.wait_sqmma()
                    else:
                        T.sync_threads()
                        T.gemm(qs, ks, score, transpose_B=True, clear_accum=True)
                    T.gemm(dos, vs, dp, transpose_B=True, clear_accum=True, wg_wait=-1)
                    for row, col in T.Parallel(query_rows, key_rows):
                        score[row, col] = score[row, col] * (scale * LOG2E) - ls[row]
                    if start < key_start + key_rows:
                        for row, col in T.Parallel(query_rows, key_rows):
                            score[row, col] = T.if_then_else(
                                key_start + col <= start + row,
                                score[row, col],
                                -T.infinity("float32"),
                            )
                    for row, col in T.Parallel(query_rows, key_rows):
                        score[row, col] = T.exp2(score[row, col])
                    if head_group == 1:
                        T.gemm(dos_last, vs_last, dp, transpose_B=True, wg_wait=-1)
                    for group in T.unroll(4, explicit=True):
                        row = lane // 128 % 2 * 32 + lane % 128 // 8 + group // 2 * 16
                        start_col = lane // 256 * 64 + lane % 8 + group % 2 * 32
                        packed = T.Ramp(0, 1, 4)
                        for item in T.unroll(4):
                            prob_packet[item] = score[row, start_col + item * 8]
                        cast_prob[packed] = T.Cast(vector_dtype, prob_packet[packed])
                        for item in T.unroll(4):
                            prob_values[row, start_col + item * 8] = cast_prob[item]
                    for row, col in T.Parallel(query_rows, key_rows):
                        prob_t[col, row] = prob_values[row, col]
                    T.wait_sqmma()
                    T.sync_threads()
                    T.gemm(prob_t, dog, grad_v, policy=T.GemmWarpPolicy.Square, wg_wait=-1)
                    for group in T.unroll(4, explicit=True):
                        row = lane // 128 % 2 * 32 + lane % 128 // 8 + group // 2 * 16
                        start_col = lane // 256 * 64 + lane % 8 + group % 2 * 32
                        packed = T.Ramp(0, 1, 4)
                        for item in T.unroll(4):
                            packet[item] = dp[row, start_col + item * 8]
                            prob_packet[item] = score[row, start_col + item * 8]
                        ds_packet[packed] = T.Cast(
                            vector_dtype,
                            prob_packet[packed]
                            * (
                                packet[packed] * T.Broadcast(T.float32(scale), 4)
                                - T.Broadcast(delta_rows[group // 2], 4)
                            ),
                        )
                        for item in T.unroll(4):
                            col = start_col + item * 8
                            ds_values[row, col] = ds_packet[item]
                    for row, col in T.Parallel(query_rows, key_rows):
                        qs[row, col] = ds_values[row, col]
                        ds_t[col, row] = ds_values[row, col]
                    T.sync_threads()
                    T.gemm(qs, kg, grad_q, clear_accum=True, wg_wait=-1)
                    T.gemm(ds_t, qg, grad_k, policy=T.GemmWarpPolicy.Square, wg_wait=-1)
                    if panel + 1 < seq // query_rows:
                        for row, channel in T.Parallel(query_rows, width):
                            next_q[row, channel] = q[bid, start + query_rows + row, head, channel]
                            next_do[row, channel] = do[bid, start + query_rows + row, head, channel]
                    T.wait_sqmma()
                    for row, channel in T.Parallel(query_rows, width):
                        T.atomic_add(dq[bid, head, start + row, channel], grad_q[row, channel])
                    T.sync_threads()
                if head_group == 1:
                    col = lane // 256 * 64 + lane % 8
                    for group in T.unroll(4, explicit=True):
                        row = lane // 128 % 2 * 64 + lane % 128 // 8 + group * 16
                        for chunk in T.unroll(2):
                            for item in T.unroll(4):
                                packet[item] = grad_k[row, col + (chunk * 4 + item) * 8]
                            converted[T.Ramp(chunk * 4, 1, 4)] = T.Cast(
                                vector_dtype, packet[T.Ramp(0, 1, 4)]
                            )
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "tileops::mla_store8",
                                T.address_of(dk[bid, key_start + row, head, col]),
                                converted.data,
                            )
                        )
                        for chunk in T.unroll(2):
                            for item in T.unroll(4):
                                packet[item] = grad_v[row, col + (chunk * 4 + item) * 8]
                            converted[T.Ramp(chunk * 4, 1, 4)] = T.Cast(
                                vector_dtype, packet[T.Ramp(0, 1, 4)]
                            )
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "tileops::mla_store8",
                                T.address_of(dv[bid, key_start + row, head, col]),
                                converted.data,
                            )
                        )
                else:
                    for row, col in T.Parallel(key_rows, width):
                        owner_lane = col // 64 * 256 + row // 64 * 128 + row % 16 * 8 + col % 8
                        slot = (row % 64 // 16 * 8 + col % 64 // 8) * 512 + owner_lane
                        T.atomic_add(dk[bid, head_kv, tile, slot], grad_k[row, col])
                        T.atomic_add(dv[bid, head_kv, tile, slot], grad_v[row, col])

        return main

    return build()


@functools.lru_cache(maxsize=32)
def unpack_query(batch, seq, heads, dtype):
    width = 128

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            source: T.Tensor((batch, heads, seq, width), "float32"),
            out: T.Tensor((batch, seq, heads, width), dtype),
        ):
            with T.Kernel(T.ceildiv(seq * width, 2048), heads, batch, threads=256) as (
                block,
                head,
                bid,
            ):
                for lane in T.Parallel(2048):
                    index = block * 2048 + lane
                    out[bid, index // width, head, index % width] = T.cast(
                        source[bid, head, index // width, index % width], dtype
                    )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def unpack_gradients(batch, seq, heads, heads_kv, dtype):
    """Cast dQ and unpack the two packed FP32 KV accumulators in one launch."""
    width, block_size = 128, 2048
    per_head_blocks = seq * width // block_size
    per_tile_blocks = KEY_ROWS * width // block_size
    cast_blocks = heads * per_head_blocks
    kv_blocks = heads_kv * per_head_blocks

    @tilelang.jit(out_idx=[])
    def build():
        packed_shape = batch, heads_kv, seq // KEY_ROWS, KEY_ROWS * width

        @T.prim_func
        def main(
            source: T.Tensor((batch, heads, seq, width), "float32"),
            packed_k: T.Tensor(packed_shape, "float32"),
            packed_v: T.Tensor(packed_shape, "float32"),
            out: T.Tensor((batch, seq, heads, width), dtype),
            dk: T.Tensor((batch, seq, heads_kv, width), dtype),
            dv: T.Tensor((batch, seq, heads_kv, width), dtype),
        ):
            with T.Kernel(cast_blocks + kv_blocks, batch, threads=256) as (block, bid):
                if block < cast_blocks:
                    head = block // per_head_blocks
                    for lane in T.Parallel(block_size):
                        index = block % per_head_blocks * block_size + lane
                        out[bid, index // width, head, index % width] = T.cast(
                            source[bid, head, index // width, index % width], dtype
                        )
                else:
                    kv_head = (block - cast_blocks) // per_head_blocks
                    packed_block = (block - cast_blocks) % per_head_blocks
                    key_tile = packed_block // per_tile_blocks
                    tile_block = packed_block % per_tile_blocks
                    for lane in T.Parallel(block_size):
                        coordinate = tile_block * block_size + lane
                        owner_lane = coordinate % 512
                        packet = coordinate // 512
                        row = (
                            key_tile * KEY_ROWS
                            + owner_lane // 128 % 2 * 64
                            + packet // 8 * 16
                            + owner_lane % 128 // 8
                        )
                        col = owner_lane // 256 * 64 + packet % 8 * 8 + owner_lane % 8
                        dk[bid, row, kv_head, col] = T.cast(
                            packed_k[bid, kv_head, key_tile, coordinate], dtype
                        )
                        dv[bid, row, kv_head, col] = T.cast(
                            packed_v[bid, kv_head, key_tile, coordinate], dtype
                        )

        return main

    return build()


def run(q, k, v, do, out, lse, dq, dk, dv):
    batch, seq, heads, width = q.shape
    heads_kv = k.shape[2]
    dtype = str(q.dtype).split(".")[-1]
    delta = torch.empty_like(lse)
    lse_log2 = torch.empty_like(lse)
    _flashattn_bwd_preprocess_kernel(batch, heads, seq, width, dtype, False, False)(
        out, do, lse, delta, lse_log2
    )
    main = key_owner(batch, seq, heads, heads_kv, dtype)
    if heads == heads_kv:
        dq_accum = torch.zeros((batch, heads, seq, width), dtype=torch.float32, device=q.device)
        main(q, k, v, do, lse_log2, delta, dq_accum, dk, dv)
        unpack_query(batch, seq, heads, dtype)(dq_accum, dq)
    else:
        scratch = torch.zeros(
            (heads + 2 * heads_kv, batch, seq, width), dtype=torch.float32, device=q.device
        )
        grad_q, grad_k, grad_v = scratch.split((heads, heads_kv, heads_kv))
        dq_accum = grad_q.view(batch, heads, seq, width)
        packed_k = grad_k.view(batch, heads_kv, seq // KEY_ROWS, KEY_ROWS * width)
        packed_v = grad_v.view_as(packed_k)
        main(q, k, v, do, lse_log2, delta, dq_accum, packed_k, packed_v)
        unpack_gradients(batch, seq, heads, heads_kv, dtype)(
            dq_accum, packed_k, packed_v, dq, dk, dv
        )
    return dq, dk, dv
