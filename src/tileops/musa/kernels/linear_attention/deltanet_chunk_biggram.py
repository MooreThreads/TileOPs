import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.linear_attention.prefill_common import L2NORM_EPS, step_size


@functools.lru_cache(maxsize=32)
def prefill_blocksolve_A_bthd_tl(
    total_tokens: int,
    num_sequences: int,
    head: int,
    key_head: int,
    chunk_size: int,
    dim_k: int,
    dtype: str,
    offsets_dtype: str,
    use_gate: bool = True,
    l2norm: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    uniform_seq_len: int = 0,
    musa: bool = False,
):
    """The per-chunk triangular inverse program for one packed shape.

    Args:
        total_tokens: Packed tokens the program reads.
        num_sequences: Rows the offsets describe.
        head: Recurrent heads.
        key_head: Key heads, which recurrent heads share in groups.
        chunk_size: Tokens one chunk of the recurrence contracts over.
        dim_k: Key width.
        dtype: TileLang name of the key dtype.
        offsets_dtype: TileLang name of the offsets dtype.
        use_gate: Read the gate; a zero-gate caller leaves it unread.
        l2norm: Take the key unnormalized and L2-normalize each head vector here.
        beta_sigmoid: Take beta as raw logits and apply the sigmoid here.
        allow_neg_eigval: Double the step size the sigmoid produces.
        uniform_seq_len: Row length where every row has one, which puts a chunk's
            bounds within reach of arithmetic; 0 reads them from the offsets.
    """
    if chunk_size != 64 or dim_k not in (64, 128):
        raise ValueError("TileLang blocksolve-A currently expects chunk64 and K in {64, 128}")
    if head % key_head != 0:
        raise ValueError(f"head ({head}) must be a multiple of key_head ({key_head})")
    if uniform_seq_len and num_sequences * uniform_seq_len != total_tokens:
        raise ValueError(
            f"uniform_seq_len ({uniform_seq_len}) over num_sequences ({num_sequences}) does "
            f"not sum to total_tokens ({total_tokens})"
        )

    group = head // key_head
    tiling = GroupTiling(num_sequences, chunk_size)

    chunks_per_sequence = tilelang.cdiv(uniform_seq_len, chunk_size) if uniform_seq_len else 0
    num_chunks = (
        num_sequences * chunks_per_sequence
        if uniform_seq_len
        else tiling.tile_upper_bound(total_tokens)
    )
    block_t = 64
    block_c = 16
    block_k = 64
    accum_dtype = "float32"
    solve_dtype = dtype

    rnorm_tokens = total_tokens if l2norm else 1

    @tilelang.jit(
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _func(threads=32):
        @T.macro
        def block_gemm(left, right, left_s, right_s, out):
            if musa:
                T.copy(left, left_s)
                T.copy(right, right_s)
                T.sync_threads()
                T.gemm(left_s, right_s, out)
            else:
                T.gemm(left, right, out)

        @T.prim_func
        def prefill_blocksolve_A_bthd_tl(
            k: T.Tensor([1, total_tokens, key_head, dim_k], dtype),
            g: T.Tensor([1, total_tokens, head], "float32"),
            beta: T.Tensor([1, total_tokens, head], dtype),
            cu_seqlens: T.Tensor([num_sequences + 1], offsets_dtype),
            A: T.Tensor([1, total_tokens, head, chunk_size], dtype),
            k_rnorm: T.Tensor([1, rnorm_tokens, key_head], accum_dtype),
        ):
            with T.Kernel(num_chunks, head, threads=threads) as (cid, hid):
                tile_cum = T.alloc_shared([num_sequences + 1], "int32")
                lo = T.alloc_local([1], "int32")
                hi = T.alloc_local([1], "int32")
                seq = T.alloc_local([1], "int32")
                first = T.alloc_local([1], "int32")
                k_full_a = T.alloc_shared([block_t, block_k], dtype)
                k_full_b = T.alloc_shared([block_t, block_k], dtype)
                gram_shared = T.alloc_shared([block_t, block_t], accum_dtype)
                g_s = T.alloc_shared([block_t], accum_dtype)
                beta_s = T.alloc_shared([block_t], dtype)
                if l2norm:
                    rnorm_s = T.alloc_shared([block_t], accum_dtype)
                a_s = T.alloc_shared([10, block_c, block_c], solve_dtype)
                i_s = T.alloc_shared([4, block_c, block_c], solve_dtype)
                work_s = T.alloc_shared([1, block_c, block_c], solve_dtype)
                gemm_left = T.alloc_shared([block_c, block_c], solve_dtype)
                gemm_right = T.alloc_shared([block_c, block_c], solve_dtype)

                G00 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G10 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G11 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G20 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G21 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G22 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G30 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G31 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G32 = T.alloc_fragment([block_c, block_c], accum_dtype)
                G33 = T.alloc_fragment([block_c, block_c], accum_dtype)
                Gfull = T.alloc_fragment([block_t, block_t], accum_dtype)
                tmp = T.alloc_fragment([block_c, block_c], accum_dtype)
                valid_chunk = T.alloc_var("bool")
                valid_chunk = True

                if uniform_seq_len:
                    row = cid // chunks_per_sequence * uniform_seq_len
                    base = row + cid % chunks_per_sequence * chunk_size
                    end = row + uniform_seq_len
                else:
                    tiling.cumsum_offsets(cu_seqlens, tile_cum)

                    last = tile_cum[num_sequences] - 1
                    valid_chunk = cid <= last
                    tiling.decode(T.min(cid, last), tile_cum, lo, hi, seq, first)
                    base = T.cast(cu_seqlens[seq[0]], "int32") + first[0]
                    end = T.cast(cu_seqlens[seq[0] + 1], "int32")

                khid = hid // group

                if use_gate:
                    for t in T.Parallel(block_t):
                        g_s[t] = g[0, T.min(base + t, end - 1), hid]
                for t in T.Parallel(block_t):
                    step = step_size(
                        beta[0, T.min(base + t, end - 1), hid], beta_sigmoid, allow_neg_eigval
                    )
                    beta_s[t] = T.if_then_else(
                        base + t < end, T.cast(step, dtype), T.cast(0, dtype)
                    )

                T.clear(G00)
                T.clear(G10)
                T.clear(G11)
                T.clear(G20)
                T.clear(G21)
                T.clear(G22)
                T.clear(G30)
                T.clear(G31)
                T.clear(G32)
                T.clear(G33)
                T.clear(Gfull)

                for kt in T.Serial(dim_k // block_k):
                    koff = kt * block_k
                    for t, d in T.Parallel(block_t, block_k):
                        kval = k[0, T.min(base + t, end - 1), khid, koff + d]
                        k_full_a[t, d] = kval
                        k_full_b[t, d] = kval
                    T.gemm(k_full_a, k_full_b, Gfull, transpose_B=True)

                T.copy(Gfull, gram_shared)
                for i, j in T.Parallel(block_c, block_c):
                    G00[i, j] = gram_shared[i, j]
                    G10[i, j] = gram_shared[block_c + i, j]
                    G11[i, j] = gram_shared[block_c + i, block_c + j]
                    G20[i, j] = gram_shared[2 * block_c + i, j]
                    G21[i, j] = gram_shared[2 * block_c + i, block_c + j]
                    G22[i, j] = gram_shared[2 * block_c + i, 2 * block_c + j]
                    G30[i, j] = gram_shared[3 * block_c + i, j]
                    G31[i, j] = gram_shared[3 * block_c + i, block_c + j]
                    G32[i, j] = gram_shared[3 * block_c + i, 2 * block_c + j]
                    G33[i, j] = gram_shared[3 * block_c + i, 3 * block_c + j]

                if l2norm:
                    for i, j in T.Parallel(block_c, block_c):
                        if i == j:
                            rnorm_s[i] = T.rsqrt(G00[i, j] + L2NORM_EPS)
                            rnorm_s[block_c + i] = T.rsqrt(G11[i, j] + L2NORM_EPS)
                            rnorm_s[2 * block_c + i] = T.rsqrt(G22[i, j] + L2NORM_EPS)
                            rnorm_s[3 * block_c + i] = T.rsqrt(G33[i, j] + L2NORM_EPS)
                    T.sync_threads()

                    if valid_chunk and hid % group == 0:
                        for t in T.Parallel(block_t):
                            if base + t < end:
                                k_rnorm[0, base + t, khid] = rnorm_s[t]
                    for i, j in T.Parallel(block_c, block_c):
                        G00[i, j] *= rnorm_s[i] * rnorm_s[j]
                        G10[i, j] *= rnorm_s[block_c + i] * rnorm_s[j]
                        G11[i, j] *= rnorm_s[block_c + i] * rnorm_s[block_c + j]
                        G20[i, j] *= rnorm_s[2 * block_c + i] * rnorm_s[j]
                        G21[i, j] *= rnorm_s[2 * block_c + i] * rnorm_s[block_c + j]
                        G22[i, j] *= rnorm_s[2 * block_c + i] * rnorm_s[2 * block_c + j]
                        G30[i, j] *= rnorm_s[3 * block_c + i] * rnorm_s[j]
                        G31[i, j] *= rnorm_s[3 * block_c + i] * rnorm_s[block_c + j]
                        G32[i, j] *= rnorm_s[3 * block_c + i] * rnorm_s[2 * block_c + j]
                        G33[i, j] *= rnorm_s[3 * block_c + i] * rnorm_s[3 * block_c + j]

                T.sync_threads()

                for i, j in T.Parallel(block_c, block_c):
                    s00 = T.cast(beta_s[i], accum_dtype) * (
                        T.exp2((g_s[i] - g_s[j]) * LOG2E) if use_gate else 1.0
                    )
                    s11 = T.cast(beta_s[block_c + i], accum_dtype) * (
                        T.exp2((g_s[block_c + i] - g_s[block_c + j]) * LOG2E) if use_gate else 1.0
                    )
                    s22 = T.cast(beta_s[2 * block_c + i], accum_dtype) * (
                        T.exp2((g_s[2 * block_c + i] - g_s[2 * block_c + j]) * LOG2E)
                        if use_gate
                        else 1.0
                    )
                    s33 = T.cast(beta_s[3 * block_c + i], accum_dtype) * (
                        T.exp2((g_s[3 * block_c + i] - g_s[3 * block_c + j]) * LOG2E)
                        if use_gate
                        else 1.0
                    )
                    s10 = T.cast(beta_s[block_c + i], accum_dtype) * (
                        T.exp2((g_s[block_c + i] - g_s[j]) * LOG2E) if use_gate else 1.0
                    )
                    s20 = T.cast(beta_s[2 * block_c + i], accum_dtype) * (
                        T.exp2((g_s[2 * block_c + i] - g_s[j]) * LOG2E) if use_gate else 1.0
                    )
                    s21 = T.cast(beta_s[2 * block_c + i], accum_dtype) * (
                        T.exp2((g_s[2 * block_c + i] - g_s[block_c + j]) * LOG2E)
                        if use_gate
                        else 1.0
                    )
                    s30 = T.cast(beta_s[3 * block_c + i], accum_dtype) * (
                        T.exp2((g_s[3 * block_c + i] - g_s[j]) * LOG2E) if use_gate else 1.0
                    )
                    s31 = T.cast(beta_s[3 * block_c + i], accum_dtype) * (
                        T.exp2((g_s[3 * block_c + i] - g_s[block_c + j]) * LOG2E)
                        if use_gate
                        else 1.0
                    )
                    s32 = T.cast(beta_s[3 * block_c + i], accum_dtype) * (
                        T.exp2((g_s[3 * block_c + i] - g_s[2 * block_c + j]) * LOG2E)
                        if use_gate
                        else 1.0
                    )
                    a_s[0, i, j] = T.if_then_else(
                        i > j,
                        -G00[i, j] * s00,
                        T.float32(0.0),
                    )
                    a_s[2, i, j] = T.if_then_else(
                        i > j,
                        -G11[i, j] * s11,
                        T.float32(0.0),
                    )
                    a_s[5, i, j] = T.if_then_else(
                        i > j,
                        -G22[i, j] * s22,
                        T.float32(0.0),
                    )
                    a_s[9, i, j] = T.if_then_else(
                        i > j,
                        -G33[i, j] * s33,
                        T.float32(0.0),
                    )
                    a_s[1, i, j] = G10[i, j] * s10
                    a_s[3, i, j] = G20[i, j] * s20
                    a_s[4, i, j] = G21[i, j] * s21
                    a_s[6, i, j] = G30[i, j] * s30
                    a_s[7, i, j] = G31[i, j] * s31
                    a_s[8, i, j] = G32[i, j] * s32
                T.sync_threads()

                x0 = T.alloc_local([block_c], accum_dtype)
                x1 = T.alloc_local([block_c], accum_dtype)
                lane = T.get_thread_binding()
                blk = lane // (block_c // 2)
                col = lane % (block_c // 2) * 2

                diag = blk * (blk + 3) // 2
                if lane < 4 * (block_c // 2):
                    for r in T.unroll(block_c):
                        e0 = T.alloc_var(accum_dtype)
                        o0 = T.alloc_var(accum_dtype)
                        e1 = T.alloc_var(accum_dtype)
                        o1 = T.alloc_var(accum_dtype)
                        e0 = T.if_then_else(r == col, T.float32(1.0), T.float32(0.0))
                        e1 = T.if_then_else(r == col + 1, T.float32(1.0), T.float32(0.0))
                        o0 = T.float32(0.0)
                        o1 = T.float32(0.0)
                        for m in T.unroll(r):
                            coef = T.cast(a_s[diag, r, m], accum_dtype)
                            if m % 2 == 0:
                                e0 += coef * x0[m]
                                e1 += coef * x1[m]
                            else:
                                o0 += coef * x0[m]
                                o1 += coef * x1[m]
                        x0[r] = e0 + o0
                        x1[r] = e1 + o1
                        i_s[blk, r, col] = T.cast(x0[r], solve_dtype)
                        i_s[blk, r, col + 1] = T.cast(x1[r], solve_dtype)
                T.sync_threads()

                T.clear(tmp)
                block_gemm(i_s[1, :, :], a_s[1, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = tmp[i, j]
                T.sync_threads()
                T.clear(tmp)
                block_gemm(work_s[0, :, :], i_s[0, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    a_s[1, i, j] = -tmp[i, j]

                T.clear(tmp)
                block_gemm(a_s[3, :, :], i_s[0, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = tmp[i, j]
                T.clear(tmp)
                block_gemm(a_s[4, :, :], a_s[1, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = work_s[0, i, j] + tmp[i, j]
                T.sync_threads()
                T.clear(tmp)
                block_gemm(i_s[2, :, :], work_s[0, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    a_s[3, i, j] = -tmp[i, j]

                T.clear(tmp)
                block_gemm(i_s[2, :, :], a_s[4, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = tmp[i, j]
                T.sync_threads()
                T.clear(tmp)
                block_gemm(work_s[0, :, :], i_s[1, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    a_s[4, i, j] = -tmp[i, j]

                T.clear(tmp)
                block_gemm(a_s[6, :, :], i_s[0, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = tmp[i, j]
                T.clear(tmp)
                block_gemm(a_s[7, :, :], a_s[1, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = work_s[0, i, j] + tmp[i, j]
                T.clear(tmp)
                block_gemm(a_s[8, :, :], a_s[3, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = work_s[0, i, j] + tmp[i, j]
                T.sync_threads()
                T.clear(tmp)
                block_gemm(i_s[3, :, :], work_s[0, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    a_s[6, i, j] = -tmp[i, j]

                T.clear(tmp)
                block_gemm(a_s[7, :, :], i_s[1, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = tmp[i, j]
                T.clear(tmp)
                block_gemm(a_s[8, :, :], a_s[4, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = work_s[0, i, j] + tmp[i, j]
                T.sync_threads()
                T.clear(tmp)
                block_gemm(i_s[3, :, :], work_s[0, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    a_s[7, i, j] = -tmp[i, j]

                T.clear(tmp)
                block_gemm(i_s[3, :, :], a_s[8, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    work_s[0, i, j] = tmp[i, j]
                T.sync_threads()
                T.clear(tmp)
                block_gemm(work_s[0, :, :], i_s[2, :, :], gemm_left, gemm_right, tmp)
                for i, j in T.Parallel(block_c, block_c):
                    a_s[8, i, j] = -tmp[i, j]
                T.sync_threads()

                for i, j in T.Parallel(block_c, block_c):
                    if valid_chunk and base + i < end:
                        A[0, base + i, hid, j] = T.cast(i_s[0, i, j], dtype)
                        A[0, base + i, hid, block_c + j] = T.cast(0, dtype)
                        A[0, base + i, hid, 2 * block_c + j] = T.cast(0, dtype)
                        A[0, base + i, hid, 3 * block_c + j] = T.cast(0, dtype)
                    if valid_chunk and base + block_c + i < end:
                        A[0, base + block_c + i, hid, j] = T.cast(a_s[1, i, j], dtype)
                        A[0, base + block_c + i, hid, block_c + j] = T.cast(i_s[1, i, j], dtype)
                        A[0, base + block_c + i, hid, 2 * block_c + j] = T.cast(0, dtype)
                        A[0, base + block_c + i, hid, 3 * block_c + j] = T.cast(0, dtype)
                    if valid_chunk and base + 2 * block_c + i < end:
                        A[0, base + 2 * block_c + i, hid, j] = T.cast(a_s[3, i, j], dtype)
                        A[0, base + 2 * block_c + i, hid, block_c + j] = T.cast(a_s[4, i, j], dtype)
                        A[0, base + 2 * block_c + i, hid, 2 * block_c + j] = T.cast(
                            i_s[2, i, j], dtype
                        )
                        A[0, base + 2 * block_c + i, hid, 3 * block_c + j] = T.cast(0, dtype)
                    if valid_chunk and base + 3 * block_c + i < end:
                        A[0, base + 3 * block_c + i, hid, j] = T.cast(a_s[6, i, j], dtype)
                        A[0, base + 3 * block_c + i, hid, block_c + j] = T.cast(a_s[7, i, j], dtype)
                        A[0, base + 3 * block_c + i, hid, 2 * block_c + j] = T.cast(
                            a_s[8, i, j], dtype
                        )
                        A[0, base + 3 * block_c + i, hid, 3 * block_c + j] = T.cast(
                            i_s[3, i, j], dtype
                        )

        return prefill_blocksolve_A_bthd_tl

    return _func(128)
