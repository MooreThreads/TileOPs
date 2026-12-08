import functools

import tilelang
import tilelang.language as T

from tileops._kernels.linear_attention.v_tile import min_gemm_n


@functools.lru_cache(maxsize=32)
def _bwd_parallel_tl(
    batch: int,
    head: int,
    seq_len: int,
    chunk_size: int,
    dim_k: int,
    dim_v: int,
    dtype: str = "float32",
):
    """Parallel per-chunk backward gradients.

    Grid: (num_chunks, batch, head) -- fully parallel across chunks.
    Computes everything that does NOT depend on dh_buf from other chunks.

    Outputs: dq, dk_partial, du_partial, v_new, dh_local and the walk's per-chunk operator
    -(w^T k).
    """
    accum_dtype = "float32"
    block_C = chunk_size
    num_chunks = seq_len // block_C

    @tilelang.jit(
        out_idx=[-6, -5, -4, -3, -2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _func(threads=256):
        if dim_v < min_gemm_n(threads):
            raise ValueError(
                f"dim_v ({dim_v}) is below the minimum T.gemm N extent "
                f"({min_gemm_n(threads)}) at {threads} threads"
            )

        @T.prim_func
        def bwd_parallel_kernel(
            do: T.Tensor([batch, head, seq_len, dim_v], dtype),
            q: T.Tensor([batch, head, seq_len, dim_k], dtype),
            k: T.Tensor([batch, head, seq_len, dim_k], dtype),
            w: T.Tensor([batch, head, seq_len, dim_k], dtype),
            u: T.Tensor([batch, head, seq_len, dim_v], dtype),
            S: T.Tensor([batch, head, num_chunks + 1, dim_k, dim_v], accum_dtype),
            dq: T.Tensor([batch, head, seq_len, dim_k], dtype),
            dk_partial: T.Tensor([batch, head, seq_len, dim_k], dtype),
            du_partial: T.Tensor([batch, head, seq_len, dim_v], dtype),
            v_new_out: T.Tensor([batch, head, seq_len, dim_v], dtype),
            dh_local: T.Tensor([batch, head, num_chunks, dim_k, dim_v], accum_dtype),
            neg_wk: T.Tensor([batch, head, num_chunks, dim_k, dim_k], dtype),
        ):
            with T.Kernel(num_chunks, batch, head, threads=threads) as (tid, bid, hid):
                q_c = T.alloc_shared([block_C, dim_k], dtype)
                k_c = T.alloc_shared([block_C, dim_k], dtype)
                w_c = T.alloc_shared([block_C, dim_k], dtype)
                u_c = T.alloc_shared([block_C, dim_v], dtype)
                do_c = T.alloc_shared([block_C, dim_v], dtype)
                do_rhs = T.alloc_shared([block_C, dim_v], dtype)
                h_c = T.alloc_shared([dim_k, dim_v], dtype)
                h_transpose = T.alloc_shared([dim_k, dim_v], dtype)
                v_new_c = T.alloc_shared([block_C, dim_v], dtype)
                attn = T.alloc_shared([block_C, block_C], dtype)
                d_v_new_c = T.alloc_shared([block_C, dim_v], dtype)
                d_attn = T.alloc_shared([block_C, block_C], dtype)
                d_attn_transpose = T.alloc_shared([block_C, block_C], dtype)
                ws_frag = T.alloc_fragment([block_C, dim_v], accum_dtype)
                attn_frag = T.alloc_fragment([block_C, block_C], accum_dtype)
                d_v_new_frag = T.alloc_fragment([block_C, dim_v], accum_dtype)
                d_attn_frag = T.alloc_fragment([block_C, block_C], accum_dtype)
                d_q_c_frag = T.alloc_fragment([block_C, dim_k], accum_dtype)
                d_k_c_frag = T.alloc_fragment([block_C, dim_k], accum_dtype)
                dh_frag = T.alloc_fragment([dim_k, dim_v], accum_dtype)

                T.copy(q[bid, hid, tid * block_C : (tid + 1) * block_C, :], q_c, disable_tma=True)
                T.copy(k[bid, hid, tid * block_C : (tid + 1) * block_C, :], k_c, disable_tma=True)
                T.clear(attn_frag)
                T.gemm(q_c, k_c, attn_frag, transpose_B=True)
                for i, j in T.Parallel(block_C, block_C):
                    attn[i, j] = T.if_then_else(i >= j, attn_frag[i, j], T.float32(0.0))

                T.copy(w[bid, hid, tid * block_C : (tid + 1) * block_C, :], w_c, disable_tma=True)
                T.copy(u[bid, hid, tid * block_C : (tid + 1) * block_C, :], u_c, disable_tma=True)
                T.copy(S[bid, hid, tid, :, :], h_c, disable_tma=True)
                T.copy(S[bid, hid, tid, :, :], h_transpose, disable_tma=True)
                T.clear(ws_frag)
                T.gemm(w_c, h_c, ws_frag)
                for i, j in T.Parallel(block_C, dim_v):
                    v_new_c[i, j] = u_c[i, j] - ws_frag[i, j]

                T.copy(
                    v_new_c,
                    v_new_out[bid, hid, tid * block_C : (tid + 1) * block_C, :],
                    disable_tma=True,
                )

                T.copy(do[bid, hid, tid * block_C : (tid + 1) * block_C, :], do_c, disable_tma=True)
                T.copy(
                    do[bid, hid, tid * block_C : (tid + 1) * block_C, :], do_rhs, disable_tma=True
                )
                T.clear(d_v_new_frag)
                T.gemm(attn, do_rhs, d_v_new_frag, transpose_A=True)
                T.copy(d_v_new_frag, d_v_new_c)

                T.clear(d_attn_frag)
                T.gemm(do_c, v_new_c, d_attn_frag, transpose_B=True)
                for i, j in T.Parallel(block_C, block_C):
                    d_attn[i, j] = T.if_then_else(i >= j, d_attn_frag[i, j], T.float32(0.0))
                    d_attn_transpose[i, j] = T.if_then_else(
                        i >= j, d_attn_frag[i, j], T.float32(0.0)
                    )

                T.clear(d_q_c_frag)
                T.gemm(do_c, h_transpose, d_q_c_frag, transpose_B=True)
                q_late = T.alloc_shared([block_C, dim_k], dtype)
                q_rhs = T.alloc_shared([block_C, dim_k], dtype)
                T.copy(
                    q[bid, hid, tid * block_C : (tid + 1) * block_C, :], q_late, disable_tma=True
                )
                T.copy(q[bid, hid, tid * block_C : (tid + 1) * block_C, :], q_rhs, disable_tma=True)
                k_late = T.alloc_shared([block_C, dim_k], dtype)
                T.copy(
                    k[bid, hid, tid * block_C : (tid + 1) * block_C, :], k_late, disable_tma=True
                )
                T.gemm(d_attn, k_late, d_q_c_frag)
                T.copy(
                    d_q_c_frag,
                    dq[bid, hid, tid * block_C : (tid + 1) * block_C, :],
                    disable_tma=True,
                )

                T.clear(d_k_c_frag)
                T.gemm(d_attn_transpose, q_rhs, d_k_c_frag, transpose_A=True)
                T.copy(
                    d_k_c_frag,
                    dk_partial[bid, hid, tid * block_C : (tid + 1) * block_C, :],
                    disable_tma=True,
                )

                T.clear(dh_frag)
                T.gemm(q_late, do_rhs, dh_frag, transpose_A=True)

                w_late = T.alloc_shared([block_C, dim_k], dtype)
                T.copy(
                    w[bid, hid, tid * block_C : (tid + 1) * block_C, :], w_late, disable_tma=True
                )
                dh_sub_frag = T.alloc_fragment([dim_k, dim_v], accum_dtype)
                T.clear(dh_sub_frag)
                T.gemm(w_late, d_v_new_c, dh_sub_frag, transpose_A=True)
                for i, j in T.Parallel(dim_k, dim_v):
                    dh_frag[i, j] -= dh_sub_frag[i, j]
                T.copy(
                    d_v_new_c,
                    du_partial[bid, hid, tid * block_C : (tid + 1) * block_C, :],
                    disable_tma=True,
                )
                T.copy(dh_frag, dh_local[bid, hid, tid, :, :], disable_tma=True)

                wk_frag = T.alloc_fragment([dim_k, dim_k], accum_dtype)
                T.clear(wk_frag)
                T.gemm(w_late, k_late, wk_frag, transpose_A=True)
                for i, j in T.Parallel(dim_k, dim_k):
                    neg_wk[bid, hid, tid, i, j] = -wk_frag[i, j]

        return bwd_parallel_kernel

    return _func
