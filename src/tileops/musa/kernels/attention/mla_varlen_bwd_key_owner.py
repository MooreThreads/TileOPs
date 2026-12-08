"""Packed key-owner MLA backward: one TME issuer and two SQMMA consumers."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=32)
def _prepare(heads, dtype):
    tokens = T.dynamic("prepare_tokens")

    @tilelang.jit(out_idx=[], target="musa")
    def build():
        @T.prim_func
        def main(
            out: T.Tensor((tokens, heads, 128), dtype),
            dout: T.Tensor((tokens, heads, 128), dtype),
            delta: T.Tensor((heads, tokens), "float32"),
            dq: T.Tensor((heads, tokens, 192), "float32"),
        ):
            with T.Kernel(T.ceildiv(tokens, 16), heads, threads=256) as (tile, head):
                product = T.alloc_fragment((16, 128), "float32")
                sums = T.alloc_fragment((16,), "float32")
                for row, channel in T.Parallel(16, 128):
                    token = tile * 16 + row
                    product[row, channel] = T.if_then_else(
                        token < tokens,
                        T.cast(out[token, head, channel], "float32")
                        * T.cast(dout[token, head, channel], "float32"),
                        0.0,
                    )
                T.reduce_sum(product, sums, dim=1)
                for row in T.Parallel(16):
                    if tile * 16 + row < tokens:
                        delta[head, tile * 16 + row] = sums[row]
                for row, channel in T.Parallel(16, 192):
                    if tile * 16 + row < tokens:
                        dq[head, tile * 16 + row, channel] = 0.0

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _key_owner(batch, heads, dtype, causal, scale):
    total_q, total_k = T.dynamic("total_q"), T.dynamic("total_k")
    block_q = block_k = 64
    score_stages = 1
    full_col = T.GemmWarpPolicy.FullCol
    full_row = T.GemmWarpPolicy.FullRow

    @tilelang.jit(
        out_idx=[],
        target="musa",
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": True,
            "tl.disable_thread_storage_sync": True,
            "tl.disable_safe_memory_legalize": True,
            "tl.enable_fast_math": True,
        },
    )
    def build():
        @T.macro
        def load(source, dest, token, head, ready, index):
            T.tma_copy(source[token : token + block_q, head, :], dest, barrier=ready[index])
            T.barrier_arrive(ready[index])

        @T.macro
        def load_q(source, wide, tail, token, head, ready, index):
            T.tma_copy(source[token : token + block_q, head, :128], wide, barrier=ready[index])
            T.tma_copy(source[token : token + block_q, head, 128:192], tail, barrier=ready[index])
            T.barrier_arrive(ready[index])

        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, 192), dtype),
            k: T.Tensor((total_k, heads, 192), dtype),
            v: T.Tensor((total_k, heads, 128), dtype),
            dout: T.Tensor((total_q, heads, 128), dtype),
            lse: T.Tensor((heads, total_q), "float32"),
            delta: T.Tensor((heads, total_q), "float32"),
            cuq: T.Tensor((batch + 1,), "int32"),
            cuk: T.Tensor((batch + 1,), "int32"),
            dq: T.Tensor((heads, total_q, 192), "float32"),
            dk: T.Tensor((total_k, heads, 192), dtype),
            dv: T.Tensor((total_k, heads, 128), dtype),
        ):
            with T.Kernel(T.ceildiv(total_k, block_k) + batch - 1, heads, threads=640) as (
                tile,
                head,
            ):
                request = T.alloc_var("int32", init=0)
                key_tile = T.alloc_var("int32", init=0)
                tile_base = T.alloc_var("int32", init=0)
                for seq in T.serial(batch):
                    tile_count = T.ceildiv(cuk[seq + 1] - cuk[seq], block_k)
                    if (tile_base <= tile) & (tile < tile_base + tile_count):
                        request = seq
                        key_tile = (tile - tile_base) * block_k
                    tile_base += tile_count
                query_begin = cuq[request]
                query_end = cuq[request + 1]
                key_begin = cuk[request]
                key_end = cuk[request + 1]
                key_token = key_begin + key_tile
                align = (key_end - key_begin) - (query_end - query_begin)
                first_q = T.max(0, (key_tile - align) // block_q) * block_q if causal else 0
                iterations = T.max(0, T.ceildiv(query_end - query_begin - first_q, block_q))

                query_score = T.alloc_shared((score_stages, block_q, 128), dtype)
                query_score_tail = T.alloc_shared((score_stages, block_q, 64), dtype)
                query_grad = T.alloc_shared((block_q, 128), dtype)
                query_grad_tail = T.alloc_shared((block_q, 64), dtype)
                out_prob = T.alloc_shared((block_q, 128), dtype)
                out_value = T.alloc_shared((block_q, 128), dtype)
                key_score = T.alloc_shared((block_k, 128), dtype)
                key_score_tail = T.alloc_shared((block_k, 64), dtype)
                key_grad = T.alloc_shared((block_k, 128), dtype)
                key_grad_tail = T.alloc_shared((block_k, 64), dtype)
                value_prob = T.alloc_shared((block_k, 128), dtype)
                prob_value = T.alloc_shared((block_q, block_k), dtype)
                ds_key = T.alloc_shared((block_q, block_k), dtype)
                ds_query = T.alloc_shared((block_q, block_k), dtype)
                key_ready = T.alloc_barrier(1)
                score_ready = T.alloc_barrier([1] * (2 * score_stages))
                score_slot_free = T.alloc_barrier([256] * (2 * score_stages))
                tensor_ready = T.alloc_barrier([1] * 6)
                score_free = T.alloc_barrier([256] * 2)
                out_value_free = T.alloc_barrier([256] * 2)
                prob_ready = T.alloc_barrier([256] * 2)
                prob_free = T.alloc_barrier([256] * 2)
                ds_ready = T.alloc_barrier([256] * 2)
                ds_free = T.alloc_barrier([256] * 2)
                ds_key_ready = T.alloc_barrier([256] * 2)
                prob = T.alloc_fragment((block_q, block_k), "float32")
                dprob = T.alloc_fragment((block_q, block_k), "float32")
                row_lse = T.alloc_fragment((block_q,), "float32")
                row_delta = T.alloc_fragment((block_q,), "float32")
                dk_acc = T.alloc_fragment((block_k, 128), "float32")
                dk_tail = T.alloc_fragment((block_k, 64), "float32")
                dv_acc = T.alloc_fragment((block_k, 128), "float32")
                dq_acc = T.alloc_fragment((block_q, 128), "float32")
                dq_tail = T.alloc_fragment((block_q, 64), "float32")

                if tile < tile_base:
                    with T.ws(4):
                        if T.get_thread_binding() == 512:
                            T.tma_copy(
                                k[key_token : key_token + block_k, head, :128],
                                key_score,
                                barrier=key_ready,
                            )
                            T.tma_copy(
                                k[key_token : key_token + block_k, head, 128:192],
                                key_score_tail,
                                barrier=key_ready,
                            )
                            T.tma_copy(
                                k[key_token : key_token + block_k, head, :128],
                                key_grad,
                                barrier=key_ready,
                            )
                            T.tma_copy(
                                k[key_token : key_token + block_k, head, 128:192],
                                key_grad_tail,
                                barrier=key_ready,
                            )
                            T.tma_copy(
                                v[key_token : key_token + block_k, head, :],
                                value_prob,
                                barrier=key_ready,
                            )
                            T.barrier_arrive(key_ready)
                        for epoch in T.serial(iterations):
                            slot = epoch % 2
                            score_slot = epoch % score_stages
                            score_id = epoch % (2 * score_stages)
                            query_token = query_begin + first_q + epoch * block_q
                            if epoch >= score_stages:
                                prev_score = epoch - score_stages
                                T.barrier_wait(
                                    score_slot_free[prev_score % (2 * score_stages)],
                                    (prev_score // (2 * score_stages)) % 2,
                                )
                            if T.get_thread_binding() == 512:
                                load_q(
                                    q,
                                    query_score[score_slot, :, :],
                                    query_score_tail[score_slot, :, :],
                                    query_token,
                                    head,
                                    score_ready,
                                    score_id,
                                )
                            if epoch > 0:
                                T.barrier_wait(score_free[(epoch - 1) % 2], ((epoch - 1) // 2) % 2)
                            if T.get_thread_binding() == 512:
                                load_q(
                                    q,
                                    query_grad,
                                    query_grad_tail,
                                    query_token,
                                    head,
                                    tensor_ready,
                                    slot,
                                )
                                load(dout, out_prob, query_token, head, tensor_ready, slot + 2)
                            if epoch > 0:
                                T.barrier_wait(
                                    out_value_free[(epoch - 1) % 2], ((epoch - 1) // 2) % 2
                                )
                            if T.get_thread_binding() == 512:
                                load(dout, out_value, query_token, head, tensor_ready, slot + 4)
                    with T.ws(0, 1):
                        T.clear(dk_acc)
                        T.clear(dk_tail)
                        T.barrier_wait(key_ready, 0)
                        for epoch in T.serial(iterations):
                            slot = epoch % 2
                            phase = (epoch // 2) % 2
                            score_slot = epoch % score_stages
                            score_id = epoch % (2 * score_stages)
                            score_phase = (epoch // (2 * score_stages)) % 2
                            query_token = query_begin + first_q + epoch * block_q
                            for row in T.Parallel(block_q):
                                q_index = query_token + row
                                row_lse[row] = T.if_then_else(
                                    q_index < query_end, lse[head, q_index] * LOG2E, 0.0
                                )
                                row_delta[row] = T.if_then_else(
                                    q_index < query_end, delta[head, q_index], 0.0
                                )
                            T.barrier_wait(score_ready[score_id], score_phase)
                            T.gemm(
                                query_score[score_slot, :, :],
                                key_score,
                                prob,
                                transpose_B=True,
                                clear_accum=True,
                                policy=full_row,
                            )
                            T.gemm(
                                query_score_tail[score_slot, :, :],
                                key_score_tail,
                                prob,
                                transpose_B=True,
                                policy=full_row,
                            )
                            T.barrier_arrive(score_slot_free[score_id])
                            full = (query_token + block_q <= query_end) & (
                                key_token + block_k <= key_end
                            )
                            off_diagonal = (
                                key_tile + block_k <= first_q + epoch * block_q + align
                                if causal
                                else True
                            )
                            if full & off_diagonal:
                                for row, col in T.Parallel(block_q, block_k):
                                    prob[row, col] = T.exp2(
                                        prob[row, col] * (scale * LOG2E) - row_lse[row]
                                    )
                            else:
                                for row, col in T.Parallel(block_q, block_k):
                                    q_index = query_token + row
                                    k_index = key_token + col
                                    inside = (q_index < query_end) & (k_index < key_end)
                                    valid = (
                                        inside
                                        & (k_index - key_begin <= q_index - query_begin + align)
                                        if causal
                                        else inside
                                    )
                                    prob[row, col] = T.if_then_else(
                                        valid,
                                        T.exp2(prob[row, col] * (scale * LOG2E) - row_lse[row]),
                                        0.0,
                                    )
                            if epoch > 0:
                                T.barrier_wait(prob_free[(epoch - 1) % 2], ((epoch - 1) // 2) % 2)
                            T.copy(prob, prob_value)
                            T.barrier_arrive(prob_ready[slot])
                            T.barrier_wait(tensor_ready[slot + 2], phase)
                            T.gemm(
                                out_prob,
                                value_prob,
                                dprob,
                                transpose_B=True,
                                clear_accum=True,
                                policy=full_row,
                            )
                            for row, col in T.Parallel(block_q, block_k):
                                dprob[row, col] = (
                                    prob[row, col] * (dprob[row, col] - row_delta[row]) * scale
                                )
                            if epoch > 0:
                                T.barrier_wait(ds_free[(epoch - 1) % 2], ((epoch - 1) // 2) % 2)
                            T.copy(dprob, ds_query)
                            T.barrier_arrive(ds_ready[slot])
                            T.copy(dprob, ds_key)
                            T.barrier_arrive(ds_key_ready[slot])
                            T.barrier_wait(ds_key_ready[slot], phase)
                            T.barrier_wait(tensor_ready[slot], phase)
                            T.gemm(ds_key, query_grad, dk_acc, transpose_A=True, policy=full_col)
                            T.gemm(
                                ds_key, query_grad_tail, dk_tail, transpose_A=True, policy=full_col
                            )
                            T.barrier_arrive(score_free[slot])
                        for row, channel in T.Parallel(block_k, 128):
                            if key_token + row < key_end:
                                dk[key_token + row, head, channel] = T.cast(
                                    dk_acc[row, channel], dtype
                                )
                        for row, channel in T.Parallel(block_k, 64):
                            if key_token + row < key_end:
                                dk[key_token + row, head, 128 + channel] = T.cast(
                                    dk_tail[row, channel], dtype
                                )
                    with T.ws(2, 3):
                        T.clear(dv_acc)
                        T.barrier_wait(key_ready, 0)
                        for epoch in T.serial(iterations):
                            slot = epoch % 2
                            phase = (epoch // 2) % 2
                            query_token = query_begin + first_q + epoch * block_q
                            T.barrier_wait(tensor_ready[slot + 4], phase)
                            T.barrier_wait(prob_ready[slot], phase)
                            T.gemm(prob_value, out_value, dv_acc, transpose_A=True, policy=full_col)
                            T.barrier_arrive(prob_free[slot])
                            T.barrier_arrive(out_value_free[slot])
                            T.barrier_wait(ds_ready[slot], phase)
                            T.gemm(ds_query, key_grad, dq_acc, clear_accum=True, policy=full_col)
                            T.gemm(
                                ds_query, key_grad_tail, dq_tail, clear_accum=True, policy=full_col
                            )
                            T.barrier_arrive(ds_free[slot])
                            for row, channel in T.Parallel(block_q, 128):
                                if query_token + row < query_end:
                                    T.atomic_add(
                                        dq[head, query_token + row, channel], dq_acc[row, channel]
                                    )
                            for row, channel in T.Parallel(block_q, 64):
                                if query_token + row < query_end:
                                    T.atomic_add(
                                        dq[head, query_token + row, 128 + channel],
                                        dq_tail[row, channel],
                                    )
                        for row, channel in T.Parallel(block_k, 128):
                            if key_token + row < key_end:
                                dv[key_token + row, head, channel] = T.cast(
                                    dv_acc[row, channel], dtype
                                )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _pack(heads, dtype):
    tokens = T.dynamic("pack_tokens")

    @tilelang.jit(out_idx=[], target="musa")
    def build():
        @T.prim_func
        def main(
            accum: T.Tensor((heads, tokens, 192), "float32"),
            dq: T.Tensor((tokens, heads, 192), dtype),
        ):
            with T.Kernel(T.ceildiv(tokens, 16), heads, threads=256) as (tile, head):
                for row, channel in T.Parallel(16, 192):
                    token = tile * 16 + row
                    if token < tokens:
                        dq[token, head, channel] = T.cast(accum[head, token, channel], dtype)

        return main

    return build()


def backward(q, k, v, out, dout, lse, cuq, cuk, causal, scale):
    tokens, heads, _ = q.shape
    dtype = str(q.dtype).split(".")[-1]
    accum = torch.empty((heads, tokens, 192), device=q.device, dtype=torch.float32)
    delta = torch.empty_like(lse)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _prepare(heads, dtype)(out, dout, delta, accum)
    _key_owner(cuq.numel() - 1, heads, dtype, causal, scale)(
        q,
        k,
        v,
        dout,
        lse,
        delta,
        cuq,
        cuk,
        accum,
        dk,
        dv,
    )
    _pack(heads, dtype)(accum, dq)
    return dq, dk, dv
