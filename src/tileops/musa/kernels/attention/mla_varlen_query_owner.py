"""Packed MLA with resident Q, K/V staging and a lane-local FP32 denominator."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=32)
def query_owner(batch, heads, dtype, causal, scale):
    total = T.dynamic("total_query")
    block_m, block_n = 256, 64
    consumers, prob_groups = 512, 4
    # Two K stages fill all 192 KiB of MP31 shared memory. MCC's precise
    # division also reserves 4 KiB statically; one K stage leaves 24 KiB free
    # without changing the query tile, consumer layout, or arithmetic.
    stages_k, stages_v = 1, 1
    rounds_k, rounds_v = 2 * stages_k, 2 * stages_v
    scale2 = scale * LOG2E
    pack_cast = dtype == "bfloat16"
    packed_layout = T.Fragment(
        (block_m, block_n),
        forward_thread_fn=lambda row, col: row // 64 * 128 + row % 16 * 8 + col % 8,
        forward_index_fn=lambda row, col: row % 64 // 16 * 8 + col // 8,
    )
    partial_layout = T.Fragment(
        (block_m, 8),
        forward_thread_fn=lambda row, lane: row // 64 * 128 + row % 16 * 8 + lane,
        forward_index_fn=lambda row, lane: row % 64 // 16,
    )
    paired_layout = T.Fragment(
        (block_m, 32),
        forward_thread_fn=lambda row, col: row // 64 * 128 + row % 16 * 8 + col % 8,
        forward_index_fn=lambda row, col: row % 64 // 16 * 4 + col // 8,
    )

    @tilelang.jit(
        out_idx=[],
        target="musa",
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": True,
            "tl.disable_thread_storage_sync": True,
            "tl.disable_safe_memory_legalize": True,
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": True,
            "tl.enable_reduce_burst": True,
        },
    )
    def build():
        @T.macro
        def update_softmax(score, peak, block_peak, paired, keep, partial, local_m, span, index):
            end_k = (index + 1) * block_n
            if scale <= 0:
                for row, col in T.Parallel(block_m, block_n):
                    score[row, col] *= scale2
            if end_k > (local_m if causal else span):
                for row, col in T.Parallel(block_m, block_n):
                    key_pos = index * block_n + col
                    valid = key_pos <= local_m + row if causal else key_pos < span
                    score[row, col] = T.if_then_else(valid, score[row, col], -T.infinity("float32"))
            for row, lane in T.Parallel(block_m, 8):
                for pack in T.vectorized(4):
                    paired[row, pack * 8 + lane] = score[row, pack * 8 + lane]
            for row, lane in T.Parallel(block_m, 8):
                for pack in T.vectorized(4):
                    paired[row, pack * 8 + lane] = T.max(
                        paired[row, pack * 8 + lane],
                        score[row, 32 + pack * 8 + lane],
                    )
            T.reduce_max(paired, block_peak, dim=1)
            for row in T.Parallel(block_m):
                if scale > 0:
                    block_peak[row] *= scale2
                block_peak[row] = T.max(peak[row], block_peak[row])
                keep[row] = T.exp2(peak[row] - block_peak[row])
                peak[row] = block_peak[row]
            for row, lane in T.Parallel(block_m, 8):
                for chunk in T.unroll(block_n // 32):
                    for pack in T.vectorized(4):
                        if scale > 0:
                            score[row, chunk * 32 + pack * 8 + lane] = T.exp2(
                                score[row, chunk * 32 + pack * 8 + lane] * scale2 - peak[row],
                            )
                        else:
                            score[row, chunk * 32 + pack * 8 + lane] = T.exp2(
                                score[row, chunk * 32 + pack * 8 + lane] - peak[row],
                            )
            for row, lane in T.Parallel(block_m, 8):
                for pack in T.vectorized(4):
                    paired[row, pack * 8 + lane] = score[row, pack * 8 + lane]
            for row, lane in T.Parallel(block_m, 8):
                for pack in T.vectorized(4):
                    paired[row, pack * 8 + lane] += score[row, 32 + pack * 8 + lane]
            for row, lane in T.Parallel(block_m, 8):
                subtotal = T.alloc_var("float32", init=0)
                for col_group in T.unroll(4):
                    subtotal += paired[row, col_group * 8 + lane]
                partial[row, lane] = partial[row, lane] * keep[row] + subtotal

        @T.prim_func
        def main(
            q: T.Tensor((total, heads, 192), dtype),
            k: T.Tensor((total, heads, 128), dtype),
            rope: T.Tensor((total, 64), dtype),
            v: T.Tensor((total, heads, 128), dtype),
            cu: T.Tensor((batch + 1,), "int32"),
            output: T.Tensor((total, heads, 128), dtype),
            lse: T.Tensor((heads, total), "float32"),
        ):
            with T.Kernel(
                heads, T.ceildiv(total, block_m) + batch - 1, threads=consumers + 128
            ) as (head, tile):
                begin = T.alloc_var("int32", init=0)
                end = T.alloc_var("int32", init=0)
                local_m = T.alloc_var("int32", init=0)
                tile_base = T.alloc_var("int32", init=0)
                for request_index in T.serial(batch):
                    request = batch - 1 - request_index if causal else request_index
                    count = T.ceildiv(cu[request + 1] - cu[request], block_m)
                    if (tile_base <= tile) & (tile < tile_base + count):
                        begin = cu[request]
                        end = cu[request + 1]
                        query_tile = tile - tile_base
                        local_m = (count - 1 - query_tile if causal else query_tile) * block_m
                    tile_base += count
                query = begin + local_m
                span = end - begin
                iterations = T.ceildiv(T.min(local_m + block_m, span) if causal else span, block_n)

                q_main = T.alloc_shared((block_m, 128), dtype)
                q_tail = T.alloc_shared((block_m, 64), dtype)
                k_main = T.alloc_shared((stages_k, block_n, 128), dtype)
                k_tail = T.alloc_shared((stages_k, block_n, 64), dtype)
                values = T.alloc_shared((stages_v, block_n, 128), dtype)
                prob = T.alloc_shared((block_m, block_n), dtype)
                q_ready = T.alloc_barrier(1)
                k_ready = T.alloc_barrier([1] * rounds_k)
                v_ready = T.alloc_barrier([1] * rounds_v)
                k_released = T.alloc_barrier([consumers] * rounds_k)
                v_released = T.alloc_barrier([consumers] * rounds_v)
                prob_ready = T.alloc_barrier([consumers // prob_groups] * (2 * prob_groups))
                prob_released = T.alloc_barrier([consumers // prob_groups] * (2 * prob_groups))
                score = T.alloc_fragment((block_m, block_n), "float32")
                out = T.alloc_fragment((block_m, 128), "float32")
                peak = T.alloc_fragment((block_m,), "float32")
                block_peak = T.alloc_fragment((block_m,), "float32")
                keep = T.alloc_fragment((block_m,), "float32")
                denom = T.alloc_fragment((block_m,), "float32")
                partial = T.alloc_fragment((block_m, 8), "float32")
                paired = T.alloc_fragment((block_m, 32), "float32")
                T.annotate_layout({partial: partial_layout, paired: paired_layout})
                packed_prob = T.alloc_fragment((block_m, block_n), dtype)
                if pack_cast:
                    T.annotate_layout({packed_prob: packed_layout})

                if tile < tile_base:
                    with T.ws(4):
                        if T.get_thread_binding() == consumers:
                            T.tma_copy(
                                q[query : query + block_m, head, :128], q_main, barrier=q_ready
                            )
                            T.tma_copy(
                                q[query : query + block_m, head, 128:192], q_tail, barrier=q_ready
                            )
                            T.barrier_arrive(q_ready)
                        for index in T.serial(iterations):
                            key = begin + index * block_n
                            if index >= stages_k:
                                previous_k = index - stages_k
                                T.barrier_wait(
                                    k_released[previous_k % rounds_k], (previous_k // rounds_k) % 2
                                )
                            if T.get_thread_binding() == consumers:
                                slot_k = index % stages_k
                                bank_k = index % rounds_k
                                T.tma_copy(
                                    k[key : key + block_n, head, :],
                                    k_main[slot_k, :, :],
                                    barrier=k_ready[bank_k],
                                )
                                T.tma_copy(
                                    rope[key : key + block_n, :],
                                    k_tail[slot_k, :, :],
                                    barrier=k_ready[bank_k],
                                )
                                T.barrier_arrive(k_ready[bank_k])
                            if index >= stages_v:
                                previous_v = index - stages_v
                                T.barrier_wait(
                                    v_released[previous_v % rounds_v], (previous_v // rounds_v) % 2
                                )
                            if T.get_thread_binding() == consumers:
                                bank_v = index % rounds_v
                                T.tma_copy(
                                    v[key : key + block_n, head, :],
                                    values[index % stages_v, :, :],
                                    barrier=v_ready[bank_v],
                                )
                                T.barrier_arrive(v_ready[bank_v])
                    with T.ws(0, 1, 2, 3):
                        T.clear(out)
                        T.clear(denom)
                        T.clear(partial)
                        T.fill(peak, -T.infinity("float32"))
                        T.barrier_wait(q_ready, 0)
                        for index in T.serial(iterations):
                            bank_k = index % rounds_k
                            slot_k = index % stages_k
                            T.barrier_wait(k_ready[bank_k], (index // rounds_k) % 2)
                            T.gemm(
                                q_main,
                                k_main[slot_k, :, :],
                                score,
                                transpose_B=True,
                                clear_accum=True,
                                policy=T.GemmWarpPolicy.FullRow,
                                wg_wait=-1,
                            )
                            T.gemm(
                                q_tail,
                                k_tail[slot_k, :, :],
                                score,
                                transpose_B=True,
                                policy=T.GemmWarpPolicy.FullRow,
                            )
                            T.barrier_arrive(k_released[bank_k])
                            update_softmax(
                                score, peak, block_peak, paired, keep, partial, local_m, span, index
                            )

                            for row, lane in T.Parallel(block_m, 8):
                                for chunk in T.unroll(128 // 32):
                                    for pack in T.vectorized(4):
                                        out[row, chunk * 32 + pack * 8 + lane] *= keep[row]
                            if pack_cast:
                                for row, lane in T.Parallel(block_m, 8):
                                    for chunk in T.unroll(block_n // 32):
                                        for pack in T.vectorized(4):
                                            packed_prob[row, chunk * 32 + pack * 8 + lane] = T.cast(
                                                score[row, chunk * 32 + pack * 8 + lane],
                                                dtype,
                                            )
                                T.copy(packed_prob, prob)
                            else:
                                T.copy(score, prob)
                            prob_bank = (index % 2) * prob_groups + T.get_thread_binding() // 128
                            prob_phase = (index // 2) % 2
                            T.barrier_arrive(prob_ready[prob_bank])
                            T.barrier_wait(prob_ready[prob_bank], prob_phase)

                            bank_v = index % rounds_v
                            T.barrier_wait(v_ready[bank_v], (index // rounds_v) % 2)
                            T.gemm(
                                prob,
                                values[index % stages_v, :, :],
                                out,
                                policy=T.GemmWarpPolicy.FullRow,
                            )
                            T.barrier_arrive(v_released[bank_v])
                            T.barrier_arrive(prob_released[prob_bank])
                            T.barrier_wait(prob_released[prob_bank], prob_phase)

                        T.reduce_sum(partial, denom, dim=1)
                        for row, col in T.Parallel(block_m, 128):
                            if query + row < end:
                                output[query + row, head, col] = T.cast(
                                    out[row, col] / denom[row], dtype
                                )
                        for row in T.Parallel(block_m):
                            if query + row < end:
                                lse[head, query + row] = (peak[row] + T.log2(denom[row])) * (
                                    1 / LOG2E
                                )

        return main

    return build()
