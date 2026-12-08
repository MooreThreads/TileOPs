"""Packed variable-length GQA prefill forward kernel.

Inputs use THD layout:
  q: [T_q, H, D]
  k/v: [T_kv, H_kv, D]

``cu_seqlens_q`` and ``cu_seqlens_kv`` describe per-request packed ranges.
Causal masking and the sliding window use bottom-right alignment per request,
matching the dense prefill contract when q_len may be smaller than kv_len.
"""

import functools
from collections.abc import Callable

import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    make_apply_softcap,
    make_online_softmax_with_mask_guard,
    make_rescale,
    make_sink_scale,
)
from tileops._kernels.attention.varlen_rope import make_varlen_query_rope
from tileops._kernels.constants import (
    LOG2E,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.grouped_tiling import GroupTiling

__all__ = ["musa_dense_prefill_kernel"]


def _stages_score_tile(block_m: int, threads: int) -> bool:
    """Whether the score tile goes through shared memory: TileLang finds no register
    layout for it when a warpgroup holds fewer than ``WGMMA_ROWS`` rows."""
    warpgroups = threads // WARPGROUP_THREADS
    return block_m // warpgroups < WGMMA_ROWS


@functools.lru_cache(maxsize=32)
def musa_dense_prefill_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    sm_scale: float | None = None,
    softcap: float = 0.0,
    dtype: str = "float16",
    window_size_left: int = -1,
    window_size_right: int = -1,
    fuse_rope: bool = False,
    max_position: int = 1,
    rotary_dim: int = 0,
    rope_layout: str = "neox",
    rope_dtype: str = "",
    has_sinks: bool = False,
    *,
    dense_seqlen_q: int,
    dense_seqlen_kv: int,
) -> Callable:
    if dense_seqlen_q < 1 or dense_seqlen_kv < 1:
        raise ValueError("dense prefill requires positive fixed sequence lengths")
    score_scale = dim**-0.5 if sm_scale is None else sm_scale
    use_softcap = softcap > 0.0
    has_left = window_size_left >= 0
    has_right = window_size_right >= 0
    scale = LOG2E if use_softcap or score_scale <= 0 else score_scale * LOG2E
    if heads % heads_kv != 0:
        raise ValueError("heads must be divisible by heads_kv")
    groups = heads // heads_kv
    accum_dtype = "float"

    @tilelang.jit(
        out_idx=[7] if fuse_rope else [5],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _gqa_prefill_varlen_fwd_func(
        block_m: int, block_n: int, num_stages: int, threads: int
    ) -> Callable:
        total_q = T.dynamic("total_q")
        total_kv = T.dynamic("total_kv")
        q_shape = (total_q, heads, dim)
        kv_shape = (total_kv, heads_kv, dim)
        online_softmax = make_online_softmax_with_mask_guard(scale, accum_dtype, block_m, block_n)
        apply_softcap = (
            make_apply_softcap(score_scale, softcap, accum_dtype, block_m, block_n)
            if use_softcap
            else None
        )
        rescale = make_rescale(block_m, dim)
        p_via_shared = _stages_score_tile(block_m, threads)
        GroupTiling(batch, block_m)
        num_q_tiles = batch * T.ceildiv(dense_seqlen_q, block_m)
        rotate_query_tile = (
            make_varlen_query_rope(
                block_m, rotary_dim, rope_layout, max_position, dtype, rope_dtype, threads=threads
            )
            if fuse_rope
            else None
        )

        sink_scale = make_sink_scale(scale, accum_dtype, block_m)

        @T.macro
        def attend(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            output,
            sinks,
            q_tile,
            by,
            rope_cos=None,
            rope_sin=None,
        ):
            """The scan, with the query tile rotated in place when the tables are passed."""
            q_shared = T.alloc_shared([block_m, dim], dtype)
            k_shared = T.alloc_shared([block_n, dim], dtype)
            v_shared = T.alloc_shared([block_n, dim], dtype)
            acc_s = T.alloc_fragment([block_m, block_n], accum_dtype)
            if p_via_shared:
                acc_s_cast = T.alloc_shared([block_m, block_n], dtype)
            else:
                acc_s_cast = T.alloc_fragment([block_m, block_n], dtype)
            acc_o = T.alloc_fragment([block_m, dim], accum_dtype)
            scores_max = T.alloc_fragment([block_m], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_m], accum_dtype)
            scores_scale = T.alloc_fragment([block_m], accum_dtype)
            scores_sum = T.alloc_fragment([block_m], accum_dtype)
            logsum = T.alloc_fragment([block_m], accum_dtype)
            inv_logsum = T.alloc_fragment([block_m], accum_dtype)
            q_row = T.alloc_local([1], "int32")
            request = T.alloc_local([1], "int32")

            tiles_per_request = T.ceildiv(dense_seqlen_q, block_m)
            request[0] = q_tile // tiles_per_request
            q_row[0] = (q_tile % tiles_per_request) * block_m
            if (request[0] < batch) & (
                q_row[0] < cu_seqlens_q[request[0] + 1] - cu_seqlens_q[request[0]]
            ):
                q_start = cu_seqlens_q[request[0]]
                kv_start = cu_seqlens_kv[request[0]]
                q_len = cu_seqlens_q[request[0] + 1] - q_start
                kv_len = cu_seqlens_kv[request[0] + 1] - kv_start
                causal_offset = kv_len - q_len
                cur_kv_head = by // groups

                if q_row[0] + block_m <= q_len:
                    T.copy(
                        q[q_start + q_row[0] : q_start + q_row[0] + block_m, by, :],
                        q_shared,
                        disable_tma=True,
                    )
                else:
                    for i, d in T.Parallel(block_m, dim):
                        q_pos = q_row[0] + i
                        if q_pos < q_len:
                            q_shared[i, d] = q[q_start + q_pos, by, d]
                        else:
                            q_shared[i, d] = T.cast(0, dtype)
                if rope_cos is not None:
                    rotate_query_tile(q_shared, rope_cos, rope_sin, causal_offset + q_row[0])

                T.clear(acc_o)
                T.clear(logsum)
                T.fill(scores_max, -T.infinity(accum_dtype))

                if is_causal:
                    loop_range = T.max(
                        0,
                        T.ceildiv(T.min(kv_len, causal_offset + q_row[0] + block_m), block_n),
                    )
                elif has_right:
                    loop_range = T.max(
                        0,
                        T.ceildiv(
                            T.min(
                                kv_len,
                                causal_offset + q_row[0] + block_m + window_size_right,
                            ),
                            block_n,
                        ),
                    )
                else:
                    loop_range = T.ceildiv(kv_len, block_n)

                if has_left:
                    k_first = T.max(0, causal_offset + q_row[0] - window_size_left) // block_n
                    loop_range = T.max(0, loop_range - k_first)

                for k_idx in T.Pipelined(loop_range, num_stages=num_stages):
                    if has_left:
                        tile_start = (k_first + k_idx) * block_n
                        tile_end = (k_first + k_idx + 1) * block_n
                    else:
                        tile_start = k_idx * block_n
                        tile_end = (k_idx + 1) * block_n
                    if tile_end <= kv_len:
                        T.copy(
                            k[kv_start + tile_start : kv_start + tile_end, cur_kv_head, :],
                            k_shared,
                            disable_tma=True,
                        )
                        T.copy(
                            v[kv_start + tile_start : kv_start + tile_end, cur_kv_head, :],
                            v_shared,
                            disable_tma=True,
                        )
                    else:
                        for j, d in T.Parallel(block_n, dim):
                            kv_pos = tile_start + j
                            if kv_pos < kv_len:
                                k_shared[j, d] = k[kv_start + kv_pos, cur_kv_head, d]
                                v_shared[j, d] = v[kv_start + kv_pos, cur_kv_head, d]
                            else:
                                k_shared[j, d] = T.cast(0, dtype)
                                v_shared[j, d] = T.cast(0, dtype)

                    for i, j in T.Parallel(block_m, block_n):
                        q_pos = q_row[0] + i
                        kv_pos = tile_start + j
                        if is_causal:
                            valid = (
                                (q_pos < q_len)
                                & (kv_pos < kv_len)
                                & (kv_pos <= q_pos + causal_offset)
                            )
                        elif has_right:
                            valid = (
                                (q_pos < q_len)
                                & (kv_pos < kv_len)
                                & (kv_pos <= q_pos + causal_offset + window_size_right)
                            )
                        else:
                            valid = (q_pos < q_len) & (kv_pos < kv_len)
                        if has_left:
                            valid = valid & (kv_pos >= q_pos + causal_offset - window_size_left)
                        acc_s[i, j] = T.if_then_else(valid, 0, -T.infinity(acc_s.dtype))
                    T.gemm(
                        q_shared,
                        k_shared,
                        acc_s,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    if use_softcap:
                        apply_softcap(acc_s)
                    elif score_scale <= 0:
                        for i, j in T.Parallel(block_m, block_n):
                            acc_s[i, j] = T.if_then_else(
                                acc_s[i, j] == -T.infinity(accum_dtype),
                                -T.infinity(accum_dtype),
                                acc_s[i, j] * score_scale,
                            )
                    online_softmax(
                        acc_s,
                        scores_max,
                        scores_max_prev,
                        scores_scale,
                        scores_sum,
                        logsum,
                    )
                    T.copy(acc_s, acc_s_cast)
                    rescale(acc_o, scores_scale)
                    T.gemm(acc_s_cast, v_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

                for i in T.Parallel(block_m):
                    inv_logsum[i] = T.if_then_else(logsum[i] > 0, 1.0 / logsum[i], 0)
                if has_sinks:
                    sink_scale(scores_max, logsum, sinks, by, inv_logsum)
                if q_row[0] + block_m <= q_len:
                    for i, j in T.Parallel(block_m, dim):
                        q_shared[i, j] = (
                            T.if_then_else(inv_logsum[i] > 0, acc_o[i, j] * inv_logsum[i], 0)
                            if has_sinks
                            else acc_o[i, j] * inv_logsum[i]
                        )
                    T.copy(
                        q_shared,
                        output[q_start + q_row[0] : q_start + q_row[0] + block_m, by, :],
                        disable_tma=True,
                    )
                else:
                    for i, j in T.Parallel(block_m, dim):
                        if (q_tile % tiles_per_request) * block_m + i < q_len:
                            output[q_start + (q_tile % tiles_per_request) * block_m + i, by, j] = (
                                T.if_then_else(inv_logsum[i] > 0, acc_o[i, j] * inv_logsum[i], 0)
                                if has_sinks
                                else acc_o[i, j] * inv_logsum[i]
                            )

        if fuse_rope:
            half = rotary_dim // 2
            table_dtype = rope_dtype or dtype

            @T.prim_func
            def _gqa_prefill_varlen_rope_fwd_main(
                q: T.Tensor(q_shape, dtype),
                k: T.Tensor(kv_shape, dtype),
                v: T.Tensor(kv_shape, dtype),
                cu_seqlens_q: T.Tensor([batch + 1], T.int32),
                cu_seqlens_kv: T.Tensor([batch + 1], T.int32),
                rope_cos: T.Tensor([max_position, half], table_dtype),
                rope_sin: T.Tensor([max_position, half], table_dtype),
                output: T.Tensor(q_shape, dtype),
                sinks: T.Tensor([heads], "float32"),
            ) -> None:
                with T.Kernel(num_q_tiles, heads, threads=threads) as (q_tile, by):
                    attend(
                        q,
                        k,
                        v,
                        cu_seqlens_q,
                        cu_seqlens_kv,
                        output,
                        sinks,
                        q_tile,
                        by,
                        rope_cos,
                        rope_sin,
                    )

            return _gqa_prefill_varlen_rope_fwd_main

        @T.prim_func
        def _gqa_prefill_varlen_fwd_main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            cu_seqlens_q: T.Tensor([batch + 1], T.int32),
            cu_seqlens_kv: T.Tensor([batch + 1], T.int32),
            output: T.Tensor(q_shape, dtype),
            sinks: T.Tensor([heads], "float32"),
        ) -> None:
            with T.Kernel(num_q_tiles, heads, threads=threads) as (q_tile, by):
                attend(q, k, v, cu_seqlens_q, cu_seqlens_kv, output, sinks, q_tile, by)

        return _gqa_prefill_varlen_fwd_main

    return _gqa_prefill_varlen_fwd_func
