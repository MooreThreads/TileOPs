import functools
import warnings
from collections.abc import Callable

import tilelang
import torch
from tilelang import language as T

from tileops._kernels.autotune import TUNING_FATAL
from tileops._kernels.constants import BF16_SPLIT_EXP2_SPAN, LOG2E
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.linear_attention.gla.chunk_bwd import (
    GLAChunkBwdKernel as BaseKernel,
)
from tileops._kernels.linear_attention.gla.chunk_bwd import (
    _gla_bwd_update_kernel,
    _split_into_ones_product,
)
from tileops._kernels.linear_attention.gla.chunk_fwd import (
    chunk_gate_cumsum,
    gla_state_walk_kernel,
    state_walk_plan,
)


def _state_mma_shared_bytes(chunk_size: int, dim_k: int, dim_v: int) -> int:
    """Budget the 16-bit MMA schedule using its live tiles, with scan scratch headroom."""
    gate_and_factors = (4 + 8 * 2) * chunk_size * dim_k
    value_and_dos = 4 * 2 * chunk_size * dim_v
    dv_phase = 2 * chunk_size * (chunk_size + dim_k) + 4 * dim_k * dim_v
    dq_dk_phase = 4 * 2 * chunk_size**2 + 2 * dim_k * dim_v
    scan_and_tail = 4 * (chunk_size + 1) * dim_k
    return gate_and_factors + value_and_dos + max(dv_phase, dq_dk_phase) + scan_and_tail


@functools.lru_cache(maxsize=32)
def _gla_bwd_chunk_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    scale: float,
    dtype: str,
    state_mma: bool,
) -> Callable:
    """dq, dk, dv and dg of every chunk in parallel, one block a (batch, head, chunk).

    With G the chunk's gate cumsum, S the state it is handed, D the gradient of the state it
    leaves and M the causal mask, A = scale M (q exp(G)) (k exp(-G))^T and dA = scale M do v^T:

    - dv = A^T do + (k exp(G_last - G)) D;
    - dq = exp(G) (dA (k exp(-G)) + scale do S^T);
    - dk = exp(-G) (dA^T (q exp(G))) + exp(G_last - G) (v D^T);
    - dg_t = sum_{t' >= t} (q dq - k dk_intra) + sum_{t' < t} k dk_state, the last row also
      taking exp(G_last) sum_v S D, where dk_state is dk's term in D and dk_intra the rest.

    Products with q exp(G) and k exp(-G) run on tensor cores; a chunk whose decay leaves
    those factors unrepresentable takes the exact per-pair form. A 16-bit input holds each
    factor and dA as a bfloat16 pair, which keeps float32-level precision.

    With room for both orientations of the 16-bit state gradient, use tensor cores for
    the two contractions in D. The scalar path avoids added shared memory or TF32 rounding.
    """
    accum_dtype = "float32"
    paired = dtype != "float32"
    factor_dtype = "bfloat16" if paired else accum_dtype
    split_dtype = "bfloat16"
    num_chunks = seq_len // chunk_size

    @tilelang.jit(
        out_idx=[-3, -2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def _chunk_func(threads=128):
        @T.prim_func
        def _main(
            q: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            k: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            v: T.Tensor([batch, seq_len, heads, dim_v], dtype),
            g: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            do: T.Tensor([batch, seq_len, heads, dim_v], dtype),
            h: T.Tensor([batch, num_chunks + 1, heads, dim_k, dim_v], accum_dtype),
            dh: T.Tensor([batch, num_chunks + 1, heads, dim_k, dim_v], accum_dtype),
            dg: T.Tensor([batch, seq_len, heads, dim_k], accum_dtype),
            dq: T.Tensor([batch, seq_len, heads, dim_k], accum_dtype),
            dk: T.Tensor([batch, seq_len, heads, dim_k], accum_dtype),
            dv: T.Tensor([batch, seq_len, heads, dim_v], accum_dtype),
        ):
            with T.Kernel(batch * heads * num_chunks, threads=threads) as bx:
                i_b = bx // (heads * num_chunks)
                i_h = (bx // num_chunks) % heads
                i_c = bx % num_chunks
                start = i_c * chunk_size

                g_s = T.alloc_shared([chunk_size, dim_k], dtype)
                g_cumsum_s = T.alloc_shared([chunk_size, dim_k], accum_dtype)
                v_s = T.alloc_shared([chunk_size, dim_v], dtype)
                do_dv_s = T.alloc_shared([chunk_size, dim_v], dtype)
                do_da_s = T.alloc_shared([chunk_size, dim_v], dtype)
                do_dq_s = T.alloc_shared([chunk_size, dim_v], dtype)
                da_hi_s = T.alloc_shared([chunk_size, chunk_size], factor_dtype)
                da_lo_s = T.alloc_shared([chunk_size, chunk_size], factor_dtype)
                da_hi_dk_s = T.alloc_shared([chunk_size, chunk_size], factor_dtype)
                da_lo_dk_s = T.alloc_shared([chunk_size, chunk_size], factor_dtype)
                k_decay_s = T.alloc_shared([chunk_size, dim_k], dtype)
                if state_mma:
                    dh_dv_s = T.alloc_shared([dim_k, dim_v], dtype)
                    dh_dk_s = T.alloc_shared([dim_v, dim_k], dtype)
                q_hi_a_s = T.alloc_shared([chunk_size, dim_k], factor_dtype)
                q_lo_a_s = T.alloc_shared([chunk_size, dim_k], factor_dtype)
                q_hi_dk_s = T.alloc_shared([chunk_size, dim_k], factor_dtype)
                q_lo_dk_s = T.alloc_shared([chunk_size, dim_k], factor_dtype)
                k_hi_a_s = T.alloc_shared([chunk_size, dim_k], factor_dtype)
                k_lo_a_s = T.alloc_shared([chunk_size, dim_k], factor_dtype)
                k_hi_dq_s = T.alloc_shared([chunk_size, dim_k], factor_dtype)
                k_lo_dq_s = T.alloc_shared([chunk_size, dim_k], factor_dtype)
                a_s = T.alloc_shared([chunk_size, chunk_size], dtype)
                h_s = T.alloc_shared([dim_k, dim_v], dtype)
                tail_s = T.alloc_shared([dim_k], accum_dtype)
                ones_s = T.alloc_shared([chunk_size, chunk_size], split_dtype)
                dg0_s = T.alloc_shared([chunk_size, dim_k], split_dtype)
                dg1_s = T.alloc_shared([chunk_size, dim_k], split_dtype)
                dg2_s = T.alloc_shared([chunk_size, dim_k], split_dtype)
                spans = T.alloc_fragment([dim_k], accum_dtype)
                span = T.alloc_fragment([1], accum_dtype)

                T.copy(g[i_b, start : start + chunk_size, i_h, :], g_s, disable_tma=True)
                chunk_gate_cumsum(g_s, g_cumsum_s, chunk_size, dim_k, threads, dtype)

                for i_k in T.Parallel(dim_k):
                    spans[i_k] = -g_cumsum_s[chunk_size - 1, i_k] * LOG2E
                T.reduce_max(spans, span, dim=0)

                T.copy(v[i_b, start : start + chunk_size, i_h, :], v_s, disable_tma=True)
                T.copy(do[i_b, start : start + chunk_size, i_h, :], do_dv_s, disable_tma=True)
                T.copy(do[i_b, start : start + chunk_size, i_h, :], do_da_s, disable_tma=True)
                T.copy(do[i_b, start : start + chunk_size, i_h, :], do_dq_s, disable_tma=True)

                state_cols = 32
                state_dot = T.alloc_fragment([dim_k, state_cols], accum_dtype)
                state_dot_sum = T.alloc_fragment([dim_k], accum_dtype)
                T.clear(state_dot_sum)
                for i_vb in T.serial(dim_v // state_cols):
                    for i_k, i_v in T.Parallel(dim_k, state_cols):
                        state_dot[i_k, i_v] = (
                            h[i_b, i_c, i_h, i_k, i_vb * state_cols + i_v]
                            * dh[i_b, i_c + 1, i_h, i_k, i_vb * state_cols + i_v]
                        )
                    T.reduce_sum(state_dot, state_dot_sum, dim=1, clear=False)
                for i_k in T.Parallel(dim_k):
                    tail_s[i_k] = state_dot_sum[i_k] * T.exp2(
                        g_cumsum_s[chunk_size - 1, i_k] * LOG2E
                    )

                a = T.alloc_fragment([chunk_size, chunk_size], accum_dtype)
                factor = T.alloc_fragment([chunk_size, dim_k], accum_dtype)
                T.clear(a)
                if span[0] < BF16_SPLIT_EXP2_SPAN:
                    for i_t, i_k in T.Parallel(chunk_size, dim_k):
                        factor[i_t, i_k] = T.cast(
                            q[i_b, start + i_t, i_h, i_k], accum_dtype
                        ) * T.exp2(g_cumsum_s[i_t, i_k] * LOG2E)
                    for i_t, i_k in T.Parallel(chunk_size, dim_k):
                        q_hi_a_s[i_t, i_k] = T.cast(factor[i_t, i_k], factor_dtype)
                        q_hi_dk_s[i_t, i_k] = T.cast(factor[i_t, i_k], factor_dtype)
                        if paired:
                            q_lo_a_s[i_t, i_k] = T.cast(
                                factor[i_t, i_k]
                                - T.cast(T.cast(factor[i_t, i_k], factor_dtype), accum_dtype),
                                factor_dtype,
                            )
                            q_lo_dk_s[i_t, i_k] = q_lo_a_s[i_t, i_k]
                    for i_t, i_k in T.Parallel(chunk_size, dim_k):
                        factor[i_t, i_k] = T.cast(
                            k[i_b, start + i_t, i_h, i_k], accum_dtype
                        ) * T.exp2(-g_cumsum_s[i_t, i_k] * LOG2E)
                    for i_t, i_k in T.Parallel(chunk_size, dim_k):
                        k_hi_a_s[i_t, i_k] = T.cast(factor[i_t, i_k], factor_dtype)
                        k_hi_dq_s[i_t, i_k] = T.cast(factor[i_t, i_k], factor_dtype)
                        if paired:
                            k_lo_a_s[i_t, i_k] = T.cast(
                                factor[i_t, i_k]
                                - T.cast(T.cast(factor[i_t, i_k], factor_dtype), accum_dtype),
                                factor_dtype,
                            )
                            k_lo_dq_s[i_t, i_k] = k_lo_a_s[i_t, i_k]
                    T.gemm(q_hi_a_s, k_hi_a_s, a, transpose_B=True)
                    if paired:
                        T.gemm(q_hi_a_s, k_lo_a_s, a, transpose_B=True)
                        T.gemm(q_lo_a_s, k_hi_a_s, a, transpose_B=True)
                else:
                    for i_k in T.Serial(dim_k):
                        for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                            a[i_t, i_j] = a[i_t, i_j] + (
                                T.cast(q[i_b, start + i_t, i_h, i_k], accum_dtype)
                                * T.cast(k[i_b, start + i_j, i_h, i_k], accum_dtype)
                                * T.exp2((g_cumsum_s[i_t, i_k] - g_cumsum_s[i_j, i_k]) * LOG2E)
                            )
                for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                    a_s[i_t, i_j] = T.cast(
                        T.if_then_else(i_j <= i_t, a[i_t, i_j] * scale, 0.0), dtype
                    )

                dv_acc = T.alloc_fragment([chunk_size, dim_v], accum_dtype)
                T.clear(dv_acc)
                T.gemm(a_s, do_dv_s, dv_acc, transpose_A=True)
                for i_t, i_k in T.Parallel(chunk_size, dim_k):
                    k_decay_s[i_t, i_k] = T.cast(
                        T.cast(k[i_b, start + i_t, i_h, i_k], accum_dtype)
                        * T.exp2((g_cumsum_s[chunk_size - 1, i_k] - g_cumsum_s[i_t, i_k]) * LOG2E),
                        dtype,
                    )

                if state_mma:
                    for i_k, i_v in T.Parallel(dim_k, dim_v):
                        state = T.cast(dh[i_b, i_c + 1, i_h, i_k, i_v], dtype)
                        dh_dv_s[i_k, i_v] = state
                        dh_dk_s[i_v, i_k] = state
                    T.gemm(k_decay_s, dh_dv_s, dv_acc)
                else:
                    for state_key in T.serial(dim_k):
                        for token, channel in T.Parallel(chunk_size, dim_v):
                            dv_acc[token, channel] += T.cast(
                                k_decay_s[token, state_key], accum_dtype
                            ) * T.cast(
                                T.cast(dh[i_b, i_c + 1, i_h, state_key, channel], dtype),
                                accum_dtype,
                            )
                T.copy(dv_acc, dv[i_b, start : start + chunk_size, i_h, :])

                dk_state = T.alloc_fragment([chunk_size, dim_k], accum_dtype)
                T.clear(dk_state)
                if state_mma:
                    T.gemm(v_s, dh_dk_s, dk_state)
                else:
                    for state_value in T.serial(dim_v):
                        for token, channel in T.Parallel(chunk_size, dim_k):
                            dk_state[token, channel] += T.cast(
                                v_s[token, state_value], accum_dtype
                            ) * T.cast(
                                T.cast(dh[i_b, i_c + 1, i_h, channel, state_value], dtype),
                                accum_dtype,
                            )
                for i_t, i_k in T.Parallel(chunk_size, dim_k):
                    dk_state[i_t, i_k] = dk_state[i_t, i_k] * T.exp2(
                        (g_cumsum_s[chunk_size - 1, i_k] - g_cumsum_s[i_t, i_k]) * LOG2E
                    )

                da = T.alloc_fragment([chunk_size, chunk_size], accum_dtype)
                T.clear(da)
                T.gemm(do_da_s, v_s, da, transpose_B=True)
                for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                    da[i_t, i_j] = T.if_then_else(i_j <= i_t, da[i_t, i_j] * scale, 0.0)
                for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                    da_hi_s[i_t, i_j] = T.cast(da[i_t, i_j], factor_dtype)
                    if paired:
                        da_lo_s[i_t, i_j] = T.cast(
                            da[i_t, i_j] - T.cast(T.cast(da[i_t, i_j], factor_dtype), accum_dtype),
                            factor_dtype,
                        )

                for i_k, i_v in T.Parallel(dim_k, dim_v):
                    h_s[i_k, i_v] = T.cast(h[i_b, i_c, i_h, i_k, i_v] * scale, dtype)
                for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                    da_hi_dk_s[i_t, i_j] = da_hi_s[i_t, i_j]
                    if paired:
                        da_lo_dk_s[i_t, i_j] = da_lo_s[i_t, i_j]

                dq_acc = T.alloc_fragment([chunk_size, dim_k], accum_dtype)
                T.clear(dq_acc)
                if span[0] < BF16_SPLIT_EXP2_SPAN:
                    T.gemm(da_hi_s, k_hi_dq_s, dq_acc)
                    if paired:
                        T.gemm(da_hi_s, k_lo_dq_s, dq_acc)
                        T.gemm(da_lo_s, k_hi_dq_s, dq_acc)
                T.gemm(do_dq_s, h_s, dq_acc, transpose_B=True)
                for i_t, i_k in T.Parallel(chunk_size, dim_k):
                    dq_acc[i_t, i_k] = dq_acc[i_t, i_k] * T.exp2(g_cumsum_s[i_t, i_k] * LOG2E)

                dk_acc = T.alloc_fragment([chunk_size, dim_k], accum_dtype)
                T.clear(dk_acc)
                if span[0] < BF16_SPLIT_EXP2_SPAN:
                    T.gemm(da_hi_dk_s, q_hi_dk_s, dk_acc, transpose_A=True)
                    if paired:
                        T.gemm(da_hi_dk_s, q_lo_dk_s, dk_acc, transpose_A=True)
                        T.gemm(da_lo_dk_s, q_hi_dk_s, dk_acc, transpose_A=True)
                    for i_t, i_k in T.Parallel(chunk_size, dim_k):
                        dk_acc[i_t, i_k] = dk_acc[i_t, i_k] * T.exp2(-g_cumsum_s[i_t, i_k] * LOG2E)
                else:
                    for i_j in T.Serial(chunk_size):
                        for i_t, i_k in T.Parallel(chunk_size, dim_k):
                            dq_acc[i_t, i_k] = dq_acc[i_t, i_k] + T.if_then_else(
                                i_j <= i_t,
                                (
                                    T.cast(da_hi_s[i_t, i_j], accum_dtype)
                                    + (T.cast(da_lo_s[i_t, i_j], accum_dtype) if paired else 0.0)
                                )
                                * T.cast(k[i_b, start + i_j, i_h, i_k], accum_dtype)
                                * T.exp2((g_cumsum_s[i_t, i_k] - g_cumsum_s[i_j, i_k]) * LOG2E),
                                0.0,
                            )
                            dk_acc[i_t, i_k] = dk_acc[i_t, i_k] + T.if_then_else(
                                i_t <= i_j,
                                (
                                    T.cast(da_hi_s[i_j, i_t], accum_dtype)
                                    + (T.cast(da_lo_s[i_j, i_t], accum_dtype) if paired else 0.0)
                                )
                                * T.cast(q[i_b, start + i_j, i_h, i_k], accum_dtype)
                                * T.exp2((g_cumsum_s[i_j, i_k] - g_cumsum_s[i_t, i_k]) * LOG2E),
                                0.0,
                            )
                T.copy(dq_acc, dq[i_b, start : start + chunk_size, i_h, :])

                for i_t, i_k in T.Parallel(chunk_size, dim_k):
                    dq_acc[i_t, i_k] = (
                        T.cast(q[i_b, start + i_t, i_h, i_k], accum_dtype) * dq_acc[i_t, i_k]
                        - T.cast(k[i_b, start + i_t, i_h, i_k], accum_dtype) * dk_acc[i_t, i_k]
                        + T.if_then_else(i_t == chunk_size - 1, tail_s[i_k], 0.0)
                    )
                for i_t, i_k in T.Parallel(chunk_size, dim_k):
                    dk_acc[i_t, i_k] = dk_acc[i_t, i_k] + dk_state[i_t, i_k]
                T.copy(dk_acc, dk[i_b, start : start + chunk_size, i_h, :])
                for i_t, i_k in T.Parallel(chunk_size, dim_k):
                    dk_state[i_t, i_k] = (
                        T.cast(k[i_b, start + i_t, i_h, i_k], accum_dtype) * dk_state[i_t, i_k]
                    )

                dg_acc = T.alloc_fragment([chunk_size, dim_k], accum_dtype)
                if chunk_size == 64:
                    T.cumsum(dq_acc, dim=0, reverse=True)
                    T.cumsum(dk_state, dg_acc, dim=0)
                else:
                    T.clear(dg_acc)
                    for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                        ones_s[i_t, i_j] = T.cast(T.if_then_else(i_t <= i_j, 1.0, 0.0), split_dtype)
                    _split_into_ones_product(
                        dq_acc, dg0_s, dg1_s, dg2_s, ones_s, dg_acc, split_dtype
                    )
                    for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                        ones_s[i_t, i_j] = T.cast(T.if_then_else(i_j < i_t, 1.0, 0.0), split_dtype)
                    _split_into_ones_product(
                        dk_state, dg0_s, dg1_s, dg2_s, ones_s, dg_acc, split_dtype
                    )
                # The MUSA backend cannot select the vector shared-memory store
                # emitted by T.copy for this BF16 fragment shape.  Store the
                # accumulated gradient elementwise instead; this keeps the
                # computation native while avoiding that unsupported lowering.
                for i_t, i_k in T.Parallel(chunk_size, dim_k):
                    if chunk_size == 64:
                        dg[i_b, start + i_t, i_h, i_k] = (
                            dq_acc[i_t, i_k] + dg_acc[i_t, i_k] - dk_state[i_t, i_k]
                        )
                    else:
                        dg[i_b, start + i_t, i_h, i_k] = dg_acc[i_t, i_k]

        return _main

    return _chunk_func


@functools.lru_cache(maxsize=32)
def _gla_bwd_midstate(batch, seq_len, heads, dim_k, dim_v, dtype):
    chunks = seq_len // 128

    @tilelang.jit(out_idx=[-1])
    def build():
        @T.prim_func
        def main(
            key: T.Tensor((batch, seq_len, heads, dim_k), dtype),
            value: T.Tensor((batch, seq_len, heads, dim_v), dtype),
            gate: T.Tensor((batch, seq_len, heads, dim_k), dtype),
            history: T.Tensor((batch, chunks + 1, heads, dim_k, dim_v), "float32"),
            expanded: T.Tensor((batch, chunks * 2 + 1, heads, dim_k, dim_v), "float32"),
        ):
            with T.Kernel(chunks, heads, batch, threads=128) as (chunk, head, bid):
                state = T.alloc_fragment((dim_k, dim_v), "float32")
                for row, col in T.Parallel(dim_k, dim_v):
                    state[row, col] = history[bid, chunk, head, row, col]
                    expanded[bid, chunk * 2, head, row, col] = state[row, col]
                for token in T.serial(64):
                    for row, col in T.Parallel(dim_k, dim_v):
                        pos = chunk * 128 + token
                        state[row, col] = state[row, col] * T.exp(
                            T.cast(gate[bid, pos, head, row], "float32")
                        ) + T.cast(key[bid, pos, head, row], "float32") * T.cast(
                            value[bid, pos, head, col], "float32"
                        )
                for row, col in T.Parallel(dim_k, dim_v):
                    expanded[bid, chunk * 2 + 1, head, row, col] = state[row, col]
                    if chunk == chunks - 1:
                        expanded[bid, chunks * 2, head, row, col] = history[
                            bid, chunks, head, row, col
                        ]

        return main

    return build()


class GLAChunkBwdKernel(BaseKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def autotune(self, warmup=10, rep=10):
        from tilelang.profiler import do_bench

        device = torch.device("musa", self.device_index)
        shape = (self.batch, self.seq_len, self.heads, self.dim_k)
        value_shape = (self.batch, self.seq_len, self.heads, self.dim_v)
        q = torch.randn(shape, device=device, dtype=self.dtype) * 0.1
        k = torch.randn_like(q) * 0.1
        v = torch.randn(value_shape, device=device, dtype=self.dtype) * 0.1
        g = -torch.rand(shape, device=device, dtype=self.dtype)
        h = (
            torch.randn(
                (
                    self.batch,
                    self.seq_len // self.chunk_size + 1,
                    self.heads,
                    self.dim_k,
                    self.dim_v,
                ),
                device=device,
                dtype=torch.float32,
            )
            * 0.01
        )
        do = torch.randn_like(v) * 0.1
        dht = torch.zeros((self.batch, self.heads, self.dim_k, self.dim_v), device=device)
        best_latency, best_config = float("inf"), None
        for config in self.tuning_candidates(self.autotune_configs):
            try:
                with self._trying(config):
                    self.forward(q, k, v, g, h, do, dht)
                    torch.musa.synchronize(device)
                    latency = do_bench(
                        lambda: self.forward(q, k, v, g, h, do, dht), warmup=warmup, rep=rep
                    )
                    if latency < best_latency:
                        best_latency, best_config = latency, config
            except TUNING_FATAL:
                raise
            except Exception as error:
                warnings.warn(
                    f"Autotune config {config} failed: {error}", RuntimeWarning, stacklevel=2
                )
        if best_config is not None:
            self._publish(best_config, self._programs)

    def forward(self, q, k, v, g, h, do, dht, has_initial_state=False):
        q, k, v, g, do = (t.to(self.dtype) for t in (q, k, v, g, do))
        programs = self.program(self._programs)
        update_fn, walk_fn, chunk_fn = programs[:3]
        update, g_last = update_fn(q, do, g)
        dh, dh0 = walk_fn(update, g_last, dht.to(torch.float32))
        if self.chunk_size == 128:
            h = programs[3](k, v, g, h.to(torch.float32))
        dg = torch.zeros((*g.shape[:-1], g.shape[-1]), dtype=torch.float32, device=g.device)
        dq, dk, dv = chunk_fn(q, k, v, g, do, h.to(torch.float32), dh, dg)
        return dq, dk, dv, dg, dh0 if has_initial_state else None

    def _programs(self, cfg):
        split = self.chunk_size == 128
        chunk_size = 64 if split else self.chunk_size
        shape = (self.batch, self.seq_len, self.heads, self.dim_k, self.dim_v, chunk_size)
        target = self.build_target
        state_mma = (
            self.dtype.itemsize == 2
            and _state_mma_shared_bytes(chunk_size, self.dim_k, self.dim_v) <= target.smem_budget
        )
        rows, stages, threads = state_walk_plan(
            self.batch,
            self.heads,
            self.dim_k,
            self.dim_v,
            cfg["num_stages"],
            target.smem_budget,
            target.sm_count,
        )
        programs = (
            CompiledProgram(
                _gla_bwd_update_kernel(*shape, self.scale, self.dtype_name)(cfg["threads"])
            ),
            CompiledProgram(
                gla_state_walk_kernel(*shape, rows, True, reverse=True)(stages, threads)
            ),
            CompiledProgram(
                _gla_bwd_chunk_kernel(*shape, self.scale, self.dtype_name, state_mma)(
                    cfg["threads"]
                )
            ),
        )
        if split:
            programs += (
                CompiledProgram(
                    _gla_bwd_midstate(
                        self.batch,
                        self.seq_len,
                        self.heads,
                        self.dim_k,
                        self.dim_v,
                        self.dtype_name,
                    )
                ),
            )
        return programs
