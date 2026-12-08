import functools
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=32)
def fused_gqa_backward(
    batch: int,
    heads: int,
    heads_kv: int,
    seq_len: int,
    dim: int,
    is_causal: bool,
    dtype: str = "float16",
) -> Callable:
    sm_scale = (1.0 / dim) ** 0.5
    scale = (1.0 / dim) ** 0.5 * LOG2E
    if heads % heads_kv != 0:
        raise ValueError("heads must be divisible by heads_kv")
    groups = heads // heads_kv
    accum_dtype = "float"
    kv_dtype = dtype if groups == 1 else accum_dtype
    musa = True
    warp_policy = T.GemmWarpPolicy.Square if seq_len > 512 else T.GemmWarpPolicy.FullRow

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_ENABLE_ASYNC_COPY: not musa,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: musa,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _gqa_bwd_wgmma_pipelined_func(
        block_m: int, block_n: int, num_stages: int, threads: int
    ) -> Callable:
        q_shape = (batch, seq_len, heads, dim)
        kv_shape = (batch, seq_len, heads_kv, dim)

        @T.prim_func
        def _gqa_bwd_wgmma_pipelined_main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            do: T.Tensor(q_shape, dtype),
            lse: T.Tensor([batch, heads, seq_len], accum_dtype),
            delta: T.Tensor([batch, heads, seq_len], accum_dtype),
            dq: T.Tensor(q_shape, accum_dtype),
            dk: T.Tensor(kv_shape, kv_dtype),
            dv: T.Tensor(kv_shape, kv_dtype),
        ) -> None:
            with T.Kernel(heads, T.ceildiv(seq_len, block_m), batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                k_shared = T.alloc_shared([block_m, dim], dtype)
                dst_shared = T.alloc_shared([block_m, block_n], dtype)
                q_frag = T.alloc_shared([block_n, dim], dtype)
                v_shared = T.alloc_shared([block_m, dim], dtype)
                qkt = T.alloc_fragment([block_m, block_n], accum_dtype)
                dst = T.alloc_fragment([block_m, block_n], accum_dtype)
                qkt_cast = (
                    T.alloc_shared([block_m, block_n], dtype)
                    if musa
                    else T.alloc_fragment([block_m, block_n], dtype)
                )
                dst_cast = (
                    T.alloc_shared([block_m, block_n], dtype)
                    if musa
                    else T.alloc_fragment([block_m, block_n], dtype)
                )
                lse_shared = T.alloc_shared([block_n], accum_dtype)
                delta_shared = T.alloc_shared([block_n], accum_dtype)
                do_shared = T.alloc_shared([block_n, dim], dtype)
                dv_frag = T.alloc_fragment([block_m, dim], accum_dtype)
                dk_frag = T.alloc_fragment([block_m, dim], accum_dtype)
                dq_frag = T.alloc_fragment([block_n, dim], accum_dtype)
                dv_shared = T.alloc_shared([block_m, dim], accum_dtype)
                dk_shared = T.alloc_shared([block_m, dim], accum_dtype)
                do_gemm_shared = T.alloc_shared([block_n, dim], dtype)
                q_gemm_shared = T.alloc_shared([block_n, dim], dtype)
                k_gemm_shared = T.alloc_shared([block_m, dim], dtype)

                if not musa:
                    T.annotate_layout(
                        {
                            dv_shared: tilelang.layout.make_swizzled_layout(dv_shared),
                            dk_shared: tilelang.layout.make_swizzled_layout(dk_shared),
                        }
                    )

                T.copy(k[bz, by * block_m : (by + 1) * block_m, bx // groups, :], k_shared)
                T.copy(v[bz, by * block_m : (by + 1) * block_m, bx // groups, :], v_shared)
                T.copy(k_shared, k_gemm_shared)
                T.clear(dv_frag)
                T.clear(dk_frag)

                loop_st = T.floordiv(by * block_m, block_n) if is_causal else 0
                loop_ed = T.ceildiv(seq_len, block_n)

                for k_idx in T.Pipelined(loop_st, loop_ed, num_stages=num_stages):
                    T.copy(q[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :], q_frag)
                    T.clear(qkt)
                    T.gemm(k_shared, q_frag, qkt, transpose_B=True, policy=warp_policy)
                    T.copy(lse[bz, bx, k_idx * block_n : (k_idx + 1) * block_n], lse_shared)
                    for i, j in T.Parallel(block_m, block_n):
                        qkt[i, j] = T.exp2(qkt[i, j] * scale - lse_shared[j])
                    if is_causal:
                        for i, j in T.Parallel(block_m, block_n):
                            qkt[i, j] = T.if_then_else(
                                by * block_m + i <= k_idx * block_n + j, qkt[i, j], 0
                            )
                    T.copy(do[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :], do_shared)
                    T.clear(dst)
                    T.gemm(v_shared, do_shared, dst, transpose_B=True, policy=warp_policy)
                    if not musa:
                        T.wait_wgmma(1)
                    T.copy(qkt, qkt_cast)
                    if musa:
                        T.copy(do_shared, do_gemm_shared)
                        T.gemm(qkt_cast, do_gemm_shared, dv_frag, policy=warp_policy)
                    else:
                        T.gemm(qkt_cast, do_shared, dv_frag, policy=T.GemmWarpPolicy.FullRow)

                    T.copy(delta[bz, bx, k_idx * block_n : (k_idx + 1) * block_n], delta_shared)

                    for i, j in T.Parallel(block_m, block_n):
                        dst_cast[i, j] = qkt[i, j] * (dst[i, j] * sm_scale - delta_shared[j])
                    if not musa:
                        T.wait_wgmma(0)
                    if musa:
                        T.copy(q_frag, q_gemm_shared)
                        T.gemm(dst_cast, q_gemm_shared, dk_frag, policy=warp_policy)
                    else:
                        T.gemm(dst_cast, q_frag, dk_frag, policy=T.GemmWarpPolicy.FullRow)
                    if not musa:
                        T.wait_wgmma(1)

                    T.copy(dst_cast, dst_shared)
                    T.clear(dq_frag)
                    if musa:
                        T.gemm(dst_shared, k_gemm_shared, dq_frag, transpose_A=True)
                    else:
                        T.gemm(dst_shared, k_shared, dq_frag, transpose_A=True)
                    if not musa:
                        T.wait_wgmma(1)
                    if not musa:
                        T.wait_wgmma(0)
                    for row, col in T.Parallel(block_n, dim):
                        if k_idx * block_n + row < seq_len:
                            T.atomic_add(dq[bz, k_idx * block_n + row, bx, col], dq_frag[row, col])
                T.copy(dv_frag, dv_shared)
                if groups == 1:
                    T.copy(dv_shared, dv[bz, by * block_m : (by + 1) * block_m, bx, :])
                else:
                    T.atomic_add(
                        dv[bz, by * block_m : (by + 1) * block_m, bx // groups, :], dv_shared
                    )
                T.copy(dk_frag, dk_shared)
                if groups == 1:
                    T.copy(dk_shared, dk[bz, by * block_m : (by + 1) * block_m, bx, :])
                else:
                    T.atomic_add(
                        dk[bz, by * block_m : (by + 1) * block_m, bx // groups, :], dk_shared
                    )

        return _gqa_bwd_wgmma_pipelined_main

    return _gqa_bwd_wgmma_pipelined_func


@functools.lru_cache(maxsize=64)
def cast_gradients(batch, seq, heads, heads_kv, dim, dtype):
    query_elements = batch * seq * heads * dim
    kv_elements = batch * seq * heads_kv * dim

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            dq_accum: T.Tensor((batch, seq, heads, dim), "float32"),
            dk_accum: T.Tensor((batch, seq, heads_kv, dim), "float32"),
            dv_accum: T.Tensor((batch, seq, heads_kv, dim), "float32"),
            dq: T.Tensor((batch, seq, heads, dim), dtype),
            dk: T.Tensor((batch, seq, heads_kv, dim), dtype),
            dv: T.Tensor((batch, seq, heads_kv, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(query_elements, 256), threads=256) as block:
                for lane in T.Parallel(256):
                    index = block * 256 + lane
                    if index < query_elements:
                        batch_index = index // (seq * heads * dim)
                        token = index // (heads * dim) % seq
                        head = index // dim % heads
                        channel = index % dim
                        dq[batch_index, token, head, channel] = T.cast(
                            dq_accum[batch_index, token, head, channel], dtype
                        )
                    if index < kv_elements:
                        batch_index = index // (seq * heads_kv * dim)
                        token = index // (heads_kv * dim) % seq
                        head = index // dim % heads_kv
                        channel = index % dim
                        dk[batch_index, token, head, channel] = T.cast(
                            dk_accum[batch_index, token, head, channel], dtype
                        )
                        dv[batch_index, token, head, channel] = T.cast(
                            dv_accum[batch_index, token, head, channel], dtype
                        )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def cast_query(batch, seq, heads, dim, dtype):
    elements = batch * seq * heads * dim

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            source: T.Tensor((batch, seq, heads, dim), "float32"),
            destination: T.Tensor((batch, seq, heads, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(elements, 256), threads=256) as block:
                for lane in T.Parallel(256):
                    index = block * 256 + lane
                    if index < elements:
                        batch_index = index // (seq * heads * dim)
                        token = index // (heads * dim) % seq
                        head = index // dim % heads
                        channel = index % dim
                        destination[batch_index, token, head, channel] = T.cast(
                            source[batch_index, token, head, channel], dtype
                        )

        return main

    return build()


def run(q, k, v, do, lse, delta, dq, dk, dv):
    batch, seq, heads, dim = q.shape
    heads_kv = k.shape[2]
    dtype = str(q.dtype).split(".")[-1]
    dq_accum = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    dk_accum = (
        dk if heads == heads_kv else torch.zeros(k.shape, dtype=torch.float32, device=k.device)
    )
    dv_accum = (
        dv if heads == heads_kv else torch.zeros(v.shape, dtype=torch.float32, device=v.device)
    )
    block_n, threads = (32, 256) if heads != heads_kv and seq <= 8 * 64 else (64, 512)
    fused_gqa_backward(batch, heads, heads_kv, seq, dim, True, dtype)(64, block_n, 0, threads)(
        q, k, v, do, lse, delta, dq_accum, dk_accum, dv_accum
    )
    if heads == heads_kv:
        cast_query(batch, seq, heads, dim, dtype)(dq_accum, dq)
    else:
        cast_gradients(batch, seq, heads, heads_kv, dim, dtype)(
            dq_accum, dk_accum, dv_accum, dq, dk, dv
        )
    return dq, dk, dv
