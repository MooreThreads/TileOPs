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
    sm_scale = (1.0 / 192) ** 0.5
    scale = (1.0 / 192) ** 0.5 * LOG2E
    accum_dtype = "float"

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_ENABLE_ASYNC_COPY: False,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _gqa_bwd_wgmma_pipelined_func(
        block_m: int, block_n: int, num_stages: int, threads: int
    ) -> Callable:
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
            dq: T.Tensor(q_shape, accum_dtype),
            dk: T.Tensor(kv_shape, dtype),
            dv: T.Tensor(v_shape, dtype),
        ) -> None:
            with T.Kernel(heads, T.ceildiv(seq_len, block_m), batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                k_shared = T.alloc_shared([block_m, dim], dtype)
                dst_shared = T.alloc_shared([block_m, block_n], dtype)
                q_frag = T.alloc_shared([block_n, dim], dtype)
                v_shared = T.alloc_shared([block_m, 128], dtype)
                qkt = T.alloc_fragment([block_m, block_n], accum_dtype)
                dst = T.alloc_fragment([block_m, block_n], accum_dtype)
                qkt_cast = T.alloc_shared([block_m, block_n], dtype)
                do_shared = T.alloc_shared([block_n, 128], dtype)
                dv_frag = T.alloc_fragment([block_m, 128], accum_dtype)
                dk_frag = T.alloc_fragment([block_m, dim], accum_dtype)
                dq_frag = T.alloc_fragment([block_n, 128], accum_dtype)
                dv_shared = T.alloc_shared([block_m, 128], accum_dtype)
                dk_shared = T.alloc_shared([block_m, dim], accum_dtype)
                do_gemm_shared = T.alloc_shared([block_n, 128], dtype)
                q_gemm_shared = T.alloc_shared([block_n, dim], dtype)
                k_gemm_shared = T.alloc_shared([block_m, 128], dtype)
                lse_shared = T.alloc_fragment([block_n], accum_dtype)
                delta_shared = T.alloc_fragment([block_n], accum_dtype)

                T.copy(k[bz, by * block_m : (by + 1) * block_m, bx, :], k_shared)
                T.copy(v[bz, by * block_m : (by + 1) * block_m, bx, :], v_shared)
                T.clear(dv_frag)
                T.clear(dk_frag)

                loop_st = T.floordiv(by * block_m, block_n) if is_causal else 0
                loop_ed = T.ceildiv(seq_len, block_n)

                for k_idx in T.Pipelined(loop_st, loop_ed, num_stages=num_stages):
                    T.copy(lse[bz, bx, k_idx * block_n : (k_idx + 1) * block_n], lse_shared)
                    T.copy(delta[bz, bx, k_idx * block_n : (k_idx + 1) * block_n], delta_shared)
                    T.copy(q[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :], q_frag)
                    T.clear(qkt)
                    T.gemm(k_shared, q_frag, qkt, transpose_B=True, policy=T.GemmWarpPolicy.Square)
                    for i, j in T.Parallel(block_m, block_n):
                        qkt[i, j] = T.exp2(qkt[i, j] * scale - lse_shared[j])
                    if is_causal:
                        for i, j in T.Parallel(block_m, block_n):
                            qkt[i, j] = T.if_then_else(
                                by * block_m + i <= k_idx * block_n + j, qkt[i, j], 0
                            )
                    T.copy(do[bz, k_idx * block_n : (k_idx + 1) * block_n, bx, :], do_shared)
                    T.clear(dst)
                    T.gemm(
                        v_shared, do_shared, dst, transpose_B=True, policy=T.GemmWarpPolicy.Square
                    )
                    T.copy(qkt, qkt_cast)
                    T.copy(do_shared, do_gemm_shared)
                    T.gemm(qkt_cast, do_gemm_shared, dv_frag, policy=T.GemmWarpPolicy.Square)

                    for i, j in T.Parallel(block_m, block_n):
                        qkt_cast[i, j] = qkt[i, j] * (dst[i, j] * sm_scale - delta_shared[j])
                    T.copy(q_frag, q_gemm_shared)
                    T.gemm(qkt_cast, q_gemm_shared, dk_frag, policy=T.GemmWarpPolicy.Square)

                    T.copy(qkt_cast, dst_shared)
                    for segment in T.serial(T.ceildiv(dim, 128)):
                        T.clear(dq_frag)
                        T.copy(k_shared[:, segment * 128 : (segment + 1) * 128], k_gemm_shared)
                        T.gemm(dst_shared, k_gemm_shared, dq_frag, transpose_A=True)
                        for row, col in T.Parallel(block_n, 128):
                            if k_idx * block_n + row < seq_len and segment * 128 + col < dim:
                                T.atomic_add(
                                    dq[bz, k_idx * block_n + row, bx, segment * 128 + col],
                                    dq_frag[row, col],
                                )
                T.copy(dv_frag, dv_shared)
                T.copy(dv_shared, dv[bz, by * block_m : (by + 1) * block_m, bx, :])
                T.copy(dk_frag, dk_shared)
                T.copy(dk_shared, dk[bz, by * block_m : (by + 1) * block_m, bx, :])

        return _gqa_bwd_wgmma_pipelined_main

    return _gqa_bwd_wgmma_pipelined_func


@functools.lru_cache(maxsize=64)
def _prepare(batch, seq, heads, dtype):
    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, seq, heads, 192), dtype),
            k: T.Tensor((batch, seq, heads, 192), dtype),
            v: T.Tensor((batch, seq, heads, 128), dtype),
            o: T.Tensor((batch, seq, heads, 128), dtype),
            do: T.Tensor((batch, seq, heads, 128), dtype),
            lse: T.Tensor((batch, heads, seq), "float32"),
            qp: T.Tensor((batch, seq, heads, 256), dtype),
            kp: T.Tensor((batch, seq, heads, 256), dtype),
            lse2: T.Tensor((batch, heads, seq), "float32"),
            delta: T.Tensor((batch, heads, seq), "float32"),
            dq: T.Tensor((batch, seq, heads, 256), "float32"),
        ):
            with T.Kernel(T.ceildiv(seq, 16), heads, batch, threads=256) as (
                tile,
                head,
                batch_index,
            ):
                products = T.alloc_fragment((16, 256), "float32")
                sums = T.alloc_fragment((16,), "float32")
                for row, channel in T.Parallel(16, 256):
                    token = tile * 16 + row
                    if token < seq:
                        qp[batch_index, token, head, channel] = T.if_then_else(
                            channel < 192, q[batch_index, token, head, channel], T.cast(0, dtype)
                        )
                        kp[batch_index, token, head, channel] = T.if_then_else(
                            channel < 192, k[batch_index, token, head, channel], T.cast(0, dtype)
                        )
                        dq[batch_index, token, head, channel] = T.float32(0)
                    products[row, channel] = T.if_then_else(
                        (token < seq) & (channel < 128),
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


@functools.lru_cache(maxsize=64)
def _unpack(batch, seq, heads, dtype):
    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            dqp: T.Tensor((batch, seq, heads, 256), "float32"),
            dkp: T.Tensor((batch, seq, heads, 256), dtype),
            dvp: T.Tensor((batch, seq, heads, 128), dtype),
            dq: T.Tensor((batch, seq, heads, 192), dtype),
            dk: T.Tensor((batch, seq, heads, 192), dtype),
            dv: T.Tensor((batch, seq, heads, 128), dtype),
        ):
            with T.Kernel(T.ceildiv(seq, 16), heads, batch, threads=256) as (
                tile,
                head,
                batch_index,
            ):
                for row, channel in T.Parallel(16, 256):
                    token = tile * 16 + row
                    if token < seq:
                        if channel < 192:
                            dq[batch_index, token, head, channel] = T.cast(
                                dqp[batch_index, token, head, channel], dtype
                            )
                            dk[batch_index, token, head, channel] = dkp[
                                batch_index, token, head, channel
                            ]
                        if channel < 128:
                            dv[batch_index, token, head, channel] = dvp[
                                batch_index, token, head, channel
                            ]

        return main

    return build()


def run(q, k, v, o, do, lse):
    batch, seq, heads, _ = q.shape
    dtype = str(q.dtype).split(".")[-1]
    padded_shape = (batch, seq, heads, 256)
    qp = torch.empty(padded_shape, device=q.device, dtype=q.dtype)
    kp = torch.empty_like(qp)
    dqp = torch.empty(padded_shape, device=q.device, dtype=torch.float32)
    dkp, dvp = torch.empty_like(qp), torch.empty_like(v)
    lse2, delta = torch.empty_like(lse), torch.empty_like(lse)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _prepare(batch, seq, heads, dtype)(q, k, v, o, do, lse, qp, kp, lse2, delta, dqp)
    fused_gqa_backward(batch, heads, heads, seq, 256, True, dtype)(128, 32, 0, 512)(
        qp, kp, v, do, lse2, delta, dqp, dkp, dvp
    )
    _unpack(batch, seq, heads, dtype)(dqp, dkp, dvp, dq, dk, dv)
    return dq, dk, dv
