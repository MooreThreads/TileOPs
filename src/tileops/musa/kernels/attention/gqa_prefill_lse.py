"""Full-tile MUSA dense causal attention with a head-major LSE output."""

from functools import lru_cache

import tilelang
import tilelang.language as T

from tileops._kernels.attention.online_softmax import (
    make_online_softmax_with_mask_guard,
    make_rescale,
)
from tileops._kernels.constants import LOG2E

BLOCK_N, STAGES = 128, 2


def aligned_lse_prefill_block_m(call):
    """Choose a full query tile with enough CTA work and shared capacity."""
    seq_q, seq_kv, dim = call.max_seqlen_q, call.seqlen_kv, call.dim
    if not call.is_causal or not 0 < seq_q <= seq_kv or seq_kv % BLOCK_N or dim % 32:
        return 0

    # The device limit covers static and dynamic shared memory together.
    # MP31's MCC math calls reserve an extra 4 KiB in the compiled kernel.
    dynamic_budget = call.smem_budget - (4096 if call.arch == 31 else 0)
    for block_m in (128, 64):
        if block_m == 128 and seq_kv < 2 * STAGES * BLOCK_N:
            continue
        shared = (block_m + 2 * STAGES * BLOCK_N) * dim + block_m * BLOCK_N
        reserve = 256 if block_m == 64 else 0
        if (
            seq_q % block_m == 0
            and call.batch * call.heads * (seq_q // block_m) >= call.sm_count
            and shared * call.dtype.itemsize + reserve <= dynamic_budget
        ):
            return block_m
    return 0


@lru_cache(maxsize=64)
def aligned_lse_prefill(batch, seq_q, seq_kv, heads, heads_kv, dim, dtype, scale, block_m):
    group = heads // heads_kv
    offset = seq_kv - seq_q
    threads = block_m * 4
    online_softmax = make_online_softmax_with_mask_guard(LOG2E, "float32", block_m, BLOCK_N)
    rescale = make_rescale(block_m, dim)

    @tilelang.jit(
        out_idx=[3, 4],
        target="musa",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        q_shape = (batch, seq_q, heads, dim)
        kv_shape = (batch, seq_kv, heads_kv, dim)

        @T.prim_func
        def main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            output: T.Tensor(q_shape, dtype),
            lse: T.Tensor((batch, heads, seq_q), "float32"),
        ):
            with T.Kernel((seq_q // block_m) * group, heads_kv, batch, threads=threads) as (
                local,
                kv_head,
                request,
            ):
                tile = local // group
                head = kv_head * group + local % group
                q_shared = T.alloc_shared((block_m, dim), dtype)
                k_shared = T.alloc_shared((BLOCK_N, dim), dtype)
                v_shared = T.alloc_shared((BLOCK_N, dim), dtype)
                scores = T.alloc_fragment((block_m, BLOCK_N), "float32")
                probs = T.alloc_shared((block_m, BLOCK_N), dtype)
                acc = T.alloc_fragment((block_m, dim), "float32")
                peak = T.alloc_fragment((block_m,), "float32")
                old_peak = T.alloc_fragment((block_m,), "float32")
                factor = T.alloc_fragment((block_m,), "float32")
                block_sum = T.alloc_fragment((block_m,), "float32")
                total = T.alloc_fragment((block_m,), "float32")
                q_row = tile * block_m
                T.copy(q[request, q_row : q_row + block_m, head, :], q_shared)
                T.clear(acc)
                T.clear(total)
                T.fill(peak, -T.infinity("float32"))
                for panel in T.Pipelined(
                    T.ceildiv(offset + q_row + block_m, BLOCK_N), num_stages=STAGES
                ):
                    key = panel * BLOCK_N
                    T.copy(k[request, key : key + BLOCK_N, kv_head, :], k_shared)
                    T.copy(v[request, key : key + BLOCK_N, kv_head, :], v_shared)
                    T.clear(scores)
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for row, col in T.Parallel(block_m, BLOCK_N):
                        scores[row, col] = T.if_then_else(
                            key + col <= offset + q_row + row,
                            scores[row, col] * T.float32(scale),
                            -T.infinity("float32"),
                        )
                    online_softmax(scores, peak, old_peak, factor, block_sum, total)
                    T.copy(scores, probs)
                    rescale(acc, factor)
                    T.gemm(probs, v_shared, acc, policy=T.GemmWarpPolicy.FullRow)

                for row, col in T.Parallel(block_m, dim):
                    q_shared[row, col] = T.cast(acc[row, col] / total[row], dtype)
                for row in T.Parallel(block_m):
                    lse[request, head, q_row + row] = peak[row] + T.log(total[row])
                T.copy(q_shared, output[request, q_row : q_row + block_m, head, :])

        return main

    return build()
