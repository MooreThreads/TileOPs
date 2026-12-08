import functools
from collections.abc import Callable
from math import gcd

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=64)
def _prepare(batch, seq, heads, dtype):
    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            o: T.Tensor((batch, seq, heads, 128), dtype),
            do: T.Tensor((batch, seq, heads, 128), dtype),
            lse: T.Tensor((batch, heads, seq), "float32"),
            lse2: T.Tensor((batch, heads, seq), "float32"),
            delta: T.Tensor((batch, heads, seq), "float32"),
        ):
            with T.Kernel(T.ceildiv(seq, 16), heads, batch, threads=256) as (
                tile,
                head,
                batch_index,
            ):
                products = T.alloc_fragment((16, 128), "float32")
                sums = T.alloc_fragment((16,), "float32")
                for row, channel in T.Parallel(16, 128):
                    token = tile * 16 + row
                    products[row, channel] = T.if_then_else(
                        token < seq,
                        T.cast(o[batch_index, token, head, channel], "float32")
                        * T.cast(do[batch_index, token, head, channel], "float32"),
                        T.float32(0),
                    )
                T.reduce_sum(products, sums, dim=1)
                for row in T.Parallel(16):
                    token = tile * 16 + row
                    if token < seq:
                        lse2[batch_index, head, token] = lse[batch_index, head, token] * T.float32(
                            LOG2E
                        )
                        delta[batch_index, head, token] = sums[row] * T.float32(192**-0.5)

        return main

    return build()


@functools.lru_cache(maxsize=32)
def fused_gqa_backward(
    batch: int,
    heads: int,
    heads_kv: int,
    seq_len: int,
    dim: int,
    is_causal: bool,
    dtype: str = "float16",
    use_strided_dkv: bool = False,
) -> Callable:
    sm_scale = (1.0 / 192) ** 0.5
    scale = (1.0 / 192) ** 0.5 * LOG2E
    accum_dtype = "float"
    vector_dtype = dtype + "x4"
    compile_flags = ["-O3", "-DENABLE_BF16"]
    if use_strided_dkv:
        compile_flags.extend(csrc_include("mla_dkv_store.h", backend="musa"))

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_ENABLE_ASYNC_COPY: False,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
            tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
            tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=compile_flags,
    )
    def _gqa_bwd_wgmma_pipelined_func(
        block_m: int, block_n: int, num_stages: int, threads: int
    ) -> Callable:
        key_tiles = (seq_len + block_m - 1) // block_m
        max_panel = 16
        short_key_grid = key_tiles < 2 * max_panel
        panel_size = max(4, gcd(key_tiles, max_panel)) if short_key_grid else max_panel
        pack_ds = (block_m, block_n, threads) == (128, 64, 512)
        strided_dkv = pack_ds and use_strided_dkv
        q_shape = (batch, seq_len, heads, dim)
        kv_shape = (batch, seq_len, heads_kv, dim)
        v_shape = (batch, seq_len, heads_kv, 128)
        do_shape = (batch, seq_len, heads, 128)

        @T.prim_func
        def _gqa_bwd_wgmma_pipelined_main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(v_shape, dtype),
            do: T.Tensor(do_shape, dtype),
            lse: T.Tensor([batch, heads, seq_len], accum_dtype),
            delta: T.Tensor([batch, heads, seq_len], accum_dtype),
            dq: T.Tensor((batch, heads, seq_len, dim), accum_dtype),
            dk: T.Tensor(kv_shape, dtype),
            dv: T.Tensor(v_shape, dtype),
        ) -> None:
            with T.Kernel(heads, key_tiles, batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                T.use_swizzle(panel_size)
                k_main = T.alloc_shared([block_m, 128], dtype)
                k_tail = T.alloc_shared([block_m, 64], dtype)
                dst_shared = T.alloc_shared([block_m, block_n], dtype)
                q_main = T.alloc_shared([block_n, 128], dtype)
                q_tail = T.alloc_shared([block_n, 64], dtype)
                v_shared = T.alloc_shared([block_m, 128], dtype)
                qkt = T.alloc_fragment([block_m, block_n], accum_dtype)
                dst = T.alloc_fragment([block_m, block_n], accum_dtype)
                if strided_dkv:
                    qkt_cast = T.alias_buffer(q_main, (block_m, block_n))
                else:
                    qkt_cast = T.alloc_shared([block_m, block_n], dtype)
                do_shared = T.alloc_shared([block_n, 128], dtype)
                dv_frag = T.alloc_fragment([block_m, 128], accum_dtype)
                dk_main = T.alloc_fragment([block_m, 128], accum_dtype)
                dk_tail = T.alloc_fragment([block_m, 64], accum_dtype)
                dq_main = T.alloc_fragment([block_n, 128], accum_dtype)
                dq_tail = T.alloc_fragment([block_n, 64], accum_dtype)
                dk_main_shared = T.alloc_shared([block_m, 128], accum_dtype)
                dk_tail_shared = T.alloc_shared([block_m, 64], accum_dtype)
                do_gemm_shared = T.alloc_shared([block_n, 128], dtype)
                q_gemm_tail = T.alloc_shared([block_n, 64], dtype)
                k_gemm_shared = T.alloc_shared([block_m, 128], dtype)
                k_gemm_tail = T.alloc_shared([block_m, 64], dtype)
                lse_shared = T.alloc_fragment([block_n], accum_dtype)
                if strided_dkv:
                    dkv_row = T.alloc_local((8,), dtype)
                    dkv_f32 = T.alloc_local((4,), accum_dtype)
                if pack_ds:
                    lane = T.get_thread_binding()
                    published = T.alloc_local((4,), dtype)
                    ds_packets = T.alloc_local((16,), dtype)
                    packet_p = T.alloc_local((4,), accum_dtype)
                    packet_dp = T.alloc_local((4,), accum_dtype)
                    packet_delta = T.alloc_local((4,), accum_dtype)
                else:
                    delta_shared = T.alloc_fragment([block_n], accum_dtype)
                q_barrier = T.alloc_barrier(threads)
                do_barrier = T.alloc_barrier(threads)

                if short_key_grid:
                    kv_barrier = T.alloc_barrier(threads)
                    T.tma_copy(
                        k[bz, by * block_m : (by + 1) * block_m, bx, :128],
                        k_main,
                        barrier=kv_barrier,
                    )
                    T.tma_copy(
                        k[bz, by * block_m : (by + 1) * block_m, bx, 128:192],
                        k_tail,
                        barrier=kv_barrier,
                    )
                    T.tma_copy(
                        v[bz, by * block_m : (by + 1) * block_m, bx, :],
                        v_shared,
                        barrier=kv_barrier,
                    )
                    T.tma_copy(
                        k[bz, by * block_m : (by + 1) * block_m, bx, :128],
                        k_gemm_shared,
                        barrier=kv_barrier,
                    )
                    T.tma_copy(
                        k[bz, by * block_m : (by + 1) * block_m, bx, 128:192],
                        k_gemm_tail,
                        barrier=kv_barrier,
                    )
                    T.barrier_arrive(kv_barrier)
                    T.mbarrier_wait_parity(kv_barrier, 0)
                else:
                    T.copy(k[bz, by * block_m : (by + 1) * block_m, bx, :128], k_main)
                    T.copy(k[bz, by * block_m : (by + 1) * block_m, bx, 128:192], k_tail)
                    T.copy(v[bz, by * block_m : (by + 1) * block_m, bx, :], v_shared)
                    T.sync_threads()
                    T.copy(k_main, k_gemm_shared)
                    T.copy(k_tail, k_gemm_tail)
                T.clear(dv_frag)
                T.clear(dk_main)
                T.clear(dk_tail)

                loop_st = T.floordiv(by * block_m, block_n) if is_causal else 0
                loop_ed = T.ceildiv(seq_len, block_n)

                if strided_dkv:
                    T.sync_threads()
                    T.annotate_layout(
                        {
                            q_main: tilelang.layout.make_sqmma_swizzled_layout(
                                q_main, swizzle_granularity=16
                            ),
                        },
                        allow_reannotation=True,
                    )
                    T.tma_copy(
                        q[bz, loop_st * block_n : (loop_st + 1) * block_n, bx, :128],
                        q_main,
                        barrier=q_barrier,
                    )
                    T.tma_copy(
                        q[bz, loop_st * block_n : (loop_st + 1) * block_n, bx, 128:192],
                        q_tail,
                        barrier=q_barrier,
                    )
                    T.barrier_arrive(q_barrier)

                for k_idx in T.Pipelined(loop_st, loop_ed, num_stages=num_stages):
                    if not strided_dkv:
                        T.sync_threads()
                        T.tma_copy(
                            q[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :128],
                            q_main,
                            barrier=q_barrier,
                        )
                        T.tma_copy(
                            q[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, 128:192],
                            q_tail,
                            barrier=q_barrier,
                        )
                        T.barrier_arrive(q_barrier)
                    T.tma_copy(
                        do[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :],
                        do_shared,
                        barrier=do_barrier,
                    )
                    T.tma_copy(
                        do[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :],
                        do_gemm_shared,
                        barrier=do_barrier,
                    )
                    T.barrier_arrive(do_barrier)
                    T.mbarrier_wait_parity(q_barrier, 0)
                    T.gemm(
                        k_main,
                        q_main,
                        qkt,
                        transpose_B=True,
                        clear_accum=True,
                        wg_wait=-1,
                        policy=T.GemmWarpPolicy.Square,
                    )
                    T.gemm(
                        k_tail,
                        q_tail,
                        qkt,
                        transpose_B=True,
                        wg_wait=-1,
                        policy=T.GemmWarpPolicy.Square,
                    )
                    T.copy(lse[bz, bx, k_idx * block_n : (k_idx + 1) * block_n], lse_shared)
                    if pack_ds:
                        for item in T.unroll(4):
                            token = k_idx * block_n + lane // 256 * 32 + lane % 8 + item * 8
                            packet_delta[item] = T.if_then_else(
                                token < seq_len, delta[bz, bx, token], T.float32(0)
                            )
                    else:
                        T.copy(delta[bz, bx, k_idx * block_n : (k_idx + 1) * block_n], delta_shared)
                    T.wait_sqmma()
                    T.sync_threads()
                    T.tma_copy(
                        q[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, 128:192],
                        q_gemm_tail,
                        barrier=q_barrier,
                    )
                    T.barrier_arrive(q_barrier)
                    T.mbarrier_wait_parity(do_barrier, 0)
                    T.gemm(
                        v_shared,
                        do_shared,
                        dst,
                        transpose_B=True,
                        clear_accum=True,
                        wg_wait=-1,
                        policy=T.GemmWarpPolicy.Square,
                    )
                    for i, j in T.Parallel(block_m, block_n):
                        qkt[i, j] = T.exp2(qkt[i, j] * scale - lse_shared[j])
                    if is_causal and k_idx * block_n < (by + 1) * block_m:
                        for i, j in T.Parallel(block_m, block_n):
                            qkt[i, j] = T.if_then_else(
                                by * block_m + i <= k_idx * block_n + j, qkt[i, j], 0
                            )
                    T.wait_sqmma()
                    if strided_dkv:
                        T.annotate_layout(
                            {
                                qkt_cast: tilelang.layout.make_sqmma_swizzled_layout(
                                    qkt_cast,
                                    swizzle_granularity=16,
                                )
                            },
                            allow_reannotation=True,
                        )
                    if pack_ds:
                        prob_items = T.Ramp(0, 1, 4)
                        for packet in T.unroll(4, explicit=True):
                            row = lane // 128 % 2 * 64 + packet * 16 + lane % 128 // 8
                            col_base = lane // 256 * 32 + lane % 8
                            for item in T.unroll(4):
                                packet_p[item] = qkt[row, col_base + item * 8]
                            published[prob_items] = T.Cast(vector_dtype, packet_p[prob_items])
                            for item in T.unroll(4):
                                qkt_cast[row, col_base + item * 8] = published[item]
                    else:
                        T.copy(qkt, qkt_cast)
                    T.sync_threads()
                    if pack_ds:
                        T.gemm(
                            qkt_cast,
                            do_gemm_shared,
                            dv_frag,
                            wg_wait=-1,
                            policy=T.GemmWarpPolicy.Square,
                        )
                        deltas = packet_delta[T.Ramp(0, 1, 4)]
                        for packet in T.unroll(4, explicit=True):
                            row = lane // 128 % 2 * 64 + packet * 16 + lane % 128 // 8
                            col_base = lane // 256 * 32 + lane % 8
                            items = T.Ramp(0, 1, 4)
                            for item in T.unroll(4):
                                col = col_base + item * 8
                                packet_dp[item] = dst[row, col]
                                packet_p[item] = qkt[row, col]
                            dp_values = packet_dp[items]
                            probabilities = packet_p[items]
                            ds_packets[T.Ramp(packet * 4, 1, 4)] = T.Cast(
                                vector_dtype,
                                probabilities
                                * T.fma4(
                                    dp_values,
                                    T.Broadcast(T.float32(sm_scale), 4),
                                    -deltas,
                                    rounding_mode="rz",
                                ),
                            )
                            for item in T.unroll(4):
                                dst_shared[row, col_base + item * 8] = ds_packets[packet * 4 + item]
                        T.wait_sqmma()
                        T.sync_threads()
                        T.tma_copy(
                            q[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :128],
                            do_gemm_shared,
                            barrier=do_barrier,
                        )
                        T.barrier_arrive(do_barrier)
                        T.gemm(
                            dst_shared,
                            k_gemm_shared,
                            dq_main,
                            transpose_A=True,
                            clear_accum=True,
                            wg_wait=-1,
                        )
                        for packet in T.unroll(4, explicit=True):
                            row = lane // 128 % 2 * 64 + packet * 16 + lane % 128 // 8
                            col_base = lane // 256 * 32 + lane % 8
                            for item in T.unroll(4):
                                qkt_cast[row, col_base + item * 8] = ds_packets[packet * 4 + item]
                        T.sync_threads()
                    else:
                        T.gemm(qkt_cast, do_gemm_shared, dv_frag, policy=T.GemmWarpPolicy.Square)
                        T.sync_threads()
                        T.tma_copy(
                            q[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :128],
                            do_gemm_shared,
                            barrier=do_barrier,
                        )
                        T.barrier_arrive(do_barrier)
                        for row, col in T.Parallel(block_m, block_n):
                            dst[row, col] = qkt[row, col] * (
                                dst[row, col] * sm_scale - delta_shared[col]
                            )
                        for row, col in T.Parallel(block_m, block_n):
                            ds = T.cast(dst[row, col], dtype)
                            qkt_cast[row, col] = ds
                            dst_shared[row, col] = ds
                        T.sync_threads()
                        T.gemm(
                            dst_shared,
                            k_gemm_shared,
                            dq_main,
                            transpose_A=True,
                            clear_accum=True,
                            wg_wait=-1,
                        )
                    T.mbarrier_wait_parity(do_barrier, 1)
                    T.gemm(
                        qkt_cast,
                        do_gemm_shared,
                        dk_main,
                        wg_wait=-1,
                        policy=T.GemmWarpPolicy.Square,
                    )
                    if pack_ds:
                        T.wait_sqmma()
                    T.mbarrier_wait_parity(q_barrier, 1)
                    T.gemm(
                        qkt_cast,
                        q_gemm_tail,
                        dk_tail,
                        wg_wait=-1 if pack_ds else 0,
                        policy=T.GemmWarpPolicy.Square,
                    )

                    for row, col in T.Parallel(block_n, 128):
                        if k_idx * block_n + row < seq_len:
                            T.atomic_add(
                                dq[bz, bx, k_idx * block_n + row, col],
                                dq_main[row, col],
                            )
                    T.gemm(dst_shared, k_gemm_tail, dq_tail, transpose_A=True, clear_accum=True)
                    if strided_dkv and k_idx + 1 < loop_ed:
                        T.sync_threads()
                        T.annotate_layout(
                            {
                                q_main: tilelang.layout.make_sqmma_swizzled_layout(
                                    q_main, swizzle_granularity=16
                                ),
                            },
                            allow_reannotation=True,
                        )
                        T.tma_copy(
                            q[bz, (k_idx + 1) * block_n : (k_idx + 2) * block_n, bx, :128],
                            q_main,
                            barrier=q_barrier,
                        )
                        T.tma_copy(
                            q[bz, (k_idx + 1) * block_n : (k_idx + 2) * block_n, bx, 128:192],
                            q_tail,
                            barrier=q_barrier,
                        )
                        T.barrier_arrive(q_barrier)
                    for row, col in T.Parallel(block_n, 64):
                        if k_idx * block_n + row < seq_len:
                            T.atomic_add(
                                dq[bz, bx, k_idx * block_n + row, 128 + col],
                                dq_tail[row, col],
                            )
                if strided_dkv:
                    for group in T.unroll(4, explicit=True):
                        row = lane // 128 % 2 * 64 + lane % 128 // 8 + group * 16
                        token = by * block_m + row
                        col_main = lane // 256 * 64 + lane % 8
                        col_tail = lane // 256 * 32 + lane % 8
                        if token < seq_len:
                            for chunk in T.unroll(2):
                                for item in T.unroll(4):
                                    dkv_f32[item] = dv_frag[row, col_main + (chunk * 4 + item) * 8]
                                dkv_row[T.Ramp(chunk * 4, 1, 4)] = T.Cast(
                                    vector_dtype, dkv_f32[T.Ramp(0, 1, 4)]
                                )
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "tileops::mla_store8",
                                    T.address_of(dv[bz, token, bx, col_main]),
                                    dkv_row.data,
                                )
                            )
                            for chunk in T.unroll(2):
                                for item in T.unroll(4):
                                    dkv_f32[item] = dk_main[row, col_main + (chunk * 4 + item) * 8]
                                dkv_row[T.Ramp(chunk * 4, 1, 4)] = T.Cast(
                                    vector_dtype, dkv_f32[T.Ramp(0, 1, 4)]
                                )
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "tileops::mla_store8",
                                    T.address_of(dk[bz, token, bx, col_main]),
                                    dkv_row.data,
                                )
                            )
                            for item in T.unroll(4):
                                dkv_f32[item] = dk_tail[row, col_tail + item * 8]
                            dkv_row[T.Ramp(0, 1, 4)] = T.Cast(
                                vector_dtype, dkv_f32[T.Ramp(0, 1, 4)]
                            )
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "tileops::mla_store4",
                                    T.address_of(dk[bz, token, bx, 128 + col_tail]),
                                    dkv_row.data,
                                )
                            )
                else:
                    T.sync_threads()
                    T.copy(dv_frag, v_shared)
                    T.sync_threads()
                    T.copy(v_shared, dv[bz, by * block_m : (by + 1) * block_m, bx, :])
                    T.sync_threads()
                    T.copy(dk_main, dk_main_shared)
                    T.copy(dk_tail, dk_tail_shared)
                    T.sync_threads()
                    T.copy(dk_main_shared, dk[bz, by * block_m : (by + 1) * block_m, bx, :128])
                    T.copy(dk_tail_shared, dk[bz, by * block_m : (by + 1) * block_m, bx, 128:192])

        return _gqa_bwd_wgmma_pipelined_main

    return _gqa_bwd_wgmma_pipelined_func


@functools.lru_cache(maxsize=64)
def _unpack(batch, seq, heads, dtype):
    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            dqp: T.Tensor((batch, heads, seq, 192), "float32"),
            dq: T.Tensor((batch, seq, heads, 192), dtype),
        ):
            with T.Kernel(T.ceildiv(seq, 16), heads, batch, threads=256) as (
                tile,
                head,
                batch_index,
            ):
                for row, channel in T.Parallel(16, 192):
                    token = tile * 16 + row
                    if token < seq:
                        dq[batch_index, token, head, channel] = T.cast(
                            dqp[batch_index, head, token, channel], dtype
                        )

        return main

    return build()


def run(q, k, v, o, do, lse):
    batch, seq, heads, _ = q.shape
    dtype = str(q.dtype).split(".")[-1]
    dqp = torch.empty((batch, heads, seq, 192), dtype=torch.float32, device=q.device)
    lse2, delta = torch.empty_like(lse), torch.empty_like(lse)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _prepare(batch, seq, heads, dtype)(o, do, lse, lse2, delta)
    dqp.zero_()
    use_strided_dkv = torch.musa.get_device_capability(q.device) == (3, 1)
    fused_gqa_backward(batch, heads, heads, seq, 192, True, dtype, use_strided_dkv)(
        128, 64, 0, 512
    )(q, k, v, do, lse2, delta, dqp, dk, dv)
    _unpack(batch, seq, heads, dtype)(dqp, dq)
    return dq, dk, dv
