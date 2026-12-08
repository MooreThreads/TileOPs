"""MUSA DSA decode builder with a separate shared value tile."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.attention.dsa.decode import DSADecodeBasicKernel, DSADecodeKernelBase
from tileops._kernels.constants import LOG2E


def parallel_gather(heads, dim, tail_dim, block_i, threads):
    return (
        heads >= 2 * block_i
        and dim >= 8 * block_i
        and heads * dim <= 128 * threads
        and tail_dim % 16 == 0
        and tail_dim <= 2 * block_i
    )


@functools.lru_cache(maxsize=32)
def _dsa_decode_basic_kernel(
    batch: int,
    seq_len: int,
    seq_len_kv: int,
    heads: int,
    dim: int,
    tail_dim: int,
    topk: int,
    kv_stride: int,
    q_start_index_s: int,
    kv_group: int = 1,
    sm_scale: float = None,
    is_causal: bool = True,
    dtype: str = "float16",
    has_attn_sink: bool = False,
    separate_value_tile: bool = False,
) -> None:
    """
    Architecture-agnostic sparse MLA forward (plain T.gemm + T.Pipelined).

    Re-implements ``_dsa_decode_kernel`` without WGMMA or warp specialization
    so it compiles on pre-SM90 targets (sm80 / sm86 / sm89). The math (online
    softmax over gathered top-k KV rows) is identical to the WGMMA version;
    only the execution strategy changes:

    - One homogeneous thread group instead of producer + 2 consumer warpgroups.
    - ``T.Pipelined`` software pipelining instead of hand-rolled double
      buffering with mbarriers.
    - Per-row KV gather via ``T.copy`` with runtime row indices.
    """
    reason = DSADecodeKernelBase.shape_refusal(dim, tail_dim, heads, kv_group, True)
    if reason is not None:
        raise ValueError(reason)
    sm_scale = ((1.0 / (dim + tail_dim)) ** 0.5 if sm_scale is None else sm_scale) * LOG2E

    head_kv = heads // kv_group
    ori_heads = heads
    indices_dtype = "int32"
    accum_dtype = "float"

    @tilelang.jit(
        out_idx=[-1],
        compile_flags=["-O3", "-DNDEBUG"]
        if separate_value_tile
        else [
            "--use_fast_math",
            "-O3",
            "-Wno-deprecated-declarations",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--ptxas-options=-v,--register-usage-level=10",
            "-DNDEBUG",
        ],
    )
    def _dsa_decode_basic_fwd_func(
        block_i: int, threads: int, num_stages: int = 2, block_h: int = 64
    ) -> None:
        if topk % block_i != 0:
            raise ValueError("otherwise will load some index=0 thus causing wrong kv to be loaded")
        i_block = block_i
        n_i = tilelang.cdiv(topk, block_i)

        d = dim
        d_tail = tail_dim
        stride_kv = kv_stride

        # A group wider than block_h is covered by several blocks; loads past the heads read
        # zero and stores there are dropped.
        replicate_h = tilelang.cdiv(head_kv, block_h) if head_kv > block_h else 1

        padded_h = max(tilelang.math.next_power_of_2(head_kv), 16)

        h_per_block = DSADecodeBasicKernel.heads_per_block(head_kv, block_h)
        use_fast_musa = separate_value_tile and parallel_gather(
            h_per_block, dim, tail_dim, i_block, threads
        )
        # Width of the tail buffers; with no tail they are allocated but never read.
        tail_cols = d_tail if d_tail > 0 else 16

        q_shape = (batch, seq_len, ori_heads, dim + tail_dim)
        kv_shape = (batch, seq_len_kv, kv_group, dim + tail_dim)
        o_shape = (batch, seq_len, ori_heads, dim)
        indices_shape = (batch, seq_len, kv_group, topk)

        @T.prim_func
        def main(
            q: T.Tensor(q_shape, dtype),
            kv: T.Tensor(kv_shape, dtype),
            indices: T.Tensor(indices_shape, indices_dtype),
            sinks: T.Tensor((ori_heads,), accum_dtype),
            output: T.Tensor(o_shape, dtype),
        ):
            with T.Kernel(seq_len * replicate_h, batch, kv_group, threads=threads) as (bx, by, bz):
                # Q/KV are split at [.., :d] / [.., d:] so the PV gemm can
                # consume kv_shared directly: V is the first `dim` columns of
                # the fused KV cache (v = kv[..., :dim]).
                q_shared = T.alloc_shared([h_per_block, d], dtype)
                q_tail_shared = T.alloc_shared([h_per_block, tail_cols], dtype)
                kv_shared = T.alloc_shared([i_block, d], dtype)
                if separate_value_tile:
                    kv_value_shared = T.alloc_shared([i_block, d], dtype)
                kv_tail_shared = T.alloc_shared([i_block, tail_cols], dtype)
                s_shared = T.alloc_shared([h_per_block, i_block], dtype)
                # Q is dead once the last QK^T gemm has been issued, so the
                # output staging reuses its shared buffer.
                o_shared = q_shared

                acc_s = T.alloc_fragment([h_per_block, i_block], accum_dtype)
                acc_o = T.alloc_fragment([h_per_block, d], accum_dtype)
                sumexp = T.alloc_fragment([h_per_block], accum_dtype)
                sumexp_i = T.alloc_fragment([h_per_block], accum_dtype)
                alpha_local = T.alloc_fragment([h_per_block], accum_dtype)
                m_i = T.alloc_fragment([h_per_block], accum_dtype)
                m_i_prev = T.alloc_fragment([h_per_block], accum_dtype)

                b_i, g_i = by, bz
                s_i = bx if replicate_h == 1 else bx // replicate_h
                q_i = q_start_index_s + s_i
                # The causal limit, clamped to the rows kv holds: a padded
                # top-k slot must not address kv past its last row.
                max_kv_i = (
                    T.min((q_i + 1) // stride_kv - 1, seq_len_kv - 1)
                    if is_causal
                    else seq_len_kv - 1
                )

                h0 = g_i * padded_h + (0 if replicate_h == 1 else (bx % replicate_h) * block_h)
                h1 = h0 + h_per_block

                T.copy(q[b_i, s_i, h0:h1, :d], q_shared)
                if d_tail > 0:
                    T.copy(q[b_i, s_i, h0:h1, d:], q_tail_shared)
                T.fill(sumexp, 0)
                T.fill(m_i, -T.infinity(accum_dtype))
                T.fill(acc_o, 0)

                for i_i in T.Pipelined(n_i, num_stages=num_stages):
                    # Gather the selected KV rows; zero the rest, so that the
                    # zero weight the mask below gives them cannot meet a NaN
                    # an earlier tile left in shared memory.
                    if use_fast_musa:
                        for r, col in T.Parallel(i_block, d):
                            kv_idx = indices[b_i, s_i, g_i, i_i * i_block + r]
                            kv_shared[r, col] = T.if_then_else(
                                (kv_idx >= 0) & (kv_idx <= max_kv_i),
                                kv[b_i, kv_idx, g_i, col],
                                0,
                            )
                        if d_tail > 0:
                            for r, col in T.Parallel(i_block, d_tail):
                                kv_idx = indices[b_i, s_i, g_i, i_i * i_block + r]
                                kv_tail_shared[r, col] = T.if_then_else(
                                    (kv_idx >= 0) & (kv_idx <= max_kv_i),
                                    kv[b_i, kv_idx, g_i, d + col],
                                    0,
                                )
                    else:
                        for r in T.serial(i_block):
                            kv_idx = indices[b_i, s_i, g_i, i_i * i_block + r]
                            if (kv_idx >= 0) & (kv_idx <= max_kv_i):
                                T.copy(kv[b_i, kv_idx, g_i, :d], kv_shared[r, :])
                                if d_tail > 0:
                                    T.copy(kv[b_i, kv_idx, g_i, d:], kv_tail_shared[r, :])
                            else:
                                T.clear(kv_shared[r, :])
                                if d_tail > 0:
                                    T.clear(kv_tail_shared[r, :])

                    # acc_s starts at 0 for valid rows / -inf for invalid
                    # ones; the gemms below accumulate onto it.
                    for h_i, bi_i in T.Parallel(h_per_block, i_block):
                        mask_idx = indices[b_i, s_i, g_i, i_i * i_block + bi_i]
                        acc_s[h_i, bi_i] = T.if_then_else(
                            (mask_idx >= 0) & (mask_idx <= max_kv_i),
                            0,
                            -T.infinity(acc_s.dtype),
                        )
                    T.gemm(
                        q_shared,
                        kv_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow
                        if use_fast_musa
                        else T.GemmWarpPolicy.FullCol,
                    )
                    if d_tail > 0:
                        T.gemm(
                            q_tail_shared,
                            kv_tail_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow
                            if use_fast_musa
                            else T.GemmWarpPolicy.FullCol,
                        )

                    # Online softmax — same math as the WGMMA version.
                    T.copy(m_i, m_i_prev)
                    T.reduce_max(acc_s, m_i, dim=1, clear=False)
                    # m_i_prev becomes the scaled max the weights subtract: 0 while the row
                    # has no valid key, so its weights are 0 instead of NaN.
                    for h_i in T.Parallel(h_per_block):
                        m_sub = T.if_then_else(
                            m_i[h_i] == -T.infinity(accum_dtype), 0.0, m_i[h_i] * sm_scale
                        )
                        alpha_local[h_i] = T.exp2(m_i_prev[h_i] * sm_scale - m_sub)
                        m_i_prev[h_i] = m_sub
                    for h_i, bi_i in T.Parallel(h_per_block, i_block):
                        acc_s[h_i, bi_i] = T.exp2(acc_s[h_i, bi_i] * sm_scale - m_i_prev[h_i])
                    T.reduce_sum(acc_s, sumexp_i, dim=1)
                    for h_i in T.Parallel(h_per_block):
                        sumexp[h_i] = sumexp[h_i] * alpha_local[h_i] + sumexp_i[h_i]
                    for h_i, d_i in T.Parallel(h_per_block, d):
                        acc_o[h_i, d_i] *= alpha_local[h_i]

                    # O += P @ V (V is kv[..., :dim]).
                    T.copy(acc_s, s_shared)
                    # MUSA's QK and PV instructions require different KV swizzles.
                    if separate_value_tile:
                        T.copy(kv_shared, kv_value_shared)
                        T.gemm(
                            s_shared,
                            kv_value_shared,
                            acc_o,
                            policy=T.GemmWarpPolicy.FullRow
                            if use_fast_musa
                            else T.GemmWarpPolicy.FullCol,
                        )
                    else:
                        T.gemm(s_shared, kv_shared, acc_o, policy=T.GemmWarpPolicy.FullCol)

                # Only a row with no valid key sums to 0; its acc_o is 0, and so is its output.
                for h_i in T.Parallel(h_per_block):
                    if has_attn_sink:
                        sumexp[h_i] += T.if_then_else(
                            (h0 + h_i < ori_heads) & (sumexp[h_i] > 0),
                            T.exp2(sinks[h0 + h_i] * LOG2E - m_i_prev[h_i]),
                            0.0,
                        )
                    sumexp[h_i] = T.if_then_else(sumexp[h_i] == 0, 1.0, sumexp[h_i])
                for h_i, d_i in T.Parallel(h_per_block, d):
                    acc_o[h_i, d_i] /= sumexp[h_i]
                if use_fast_musa:
                    for h_i, d_i in T.Parallel(h_per_block, d):
                        if h0 + h_i < ori_heads:
                            output[b_i, s_i, h0 + h_i, d_i] = T.cast(acc_o[h_i, d_i], dtype)
                else:
                    T.copy(acc_o, o_shared)
                    T.copy(o_shared, output[b_i, s_i, h0:h1, :d])

        return main

    return _dsa_decode_basic_fwd_func
