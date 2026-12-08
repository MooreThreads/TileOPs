import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.linear_attention.prefill_common import (
    L2NORM_EPS,
    softplus,
    step_size,
    token_tensor,
)


@tilelang.jit(
    out_idx=[-1], target="musa", compile_flags=["-O3", "-DENABLE_BF16", "--use_fast_math"]
)
def prefill_chunk_local_cumsum_bthd_tl(
    total_tokens: int,
    num_sequences: int,
    head: int,
    chunk_size: int,
    dtype: str,
    offsets_dtype: str,
    gate_in_kernel: bool = False,
    g_stride: int | None = None,
):
    """Build the FP32 inclusive gate prefix, reset at each packed sequence chunk."""
    tiling = GroupTiling(num_sequences, chunk_size)
    num_chunks = tiling.tile_upper_bound(total_tokens)
    head_tile = min(head, 64)
    slabs = tilelang.cdiv(head, head_tile)
    shape = (1, total_tokens, head)

    @T.macro
    def accumulate(chunk, slab, g, offsets, a_log, dt_bias, out):
        tile_cum = T.alloc_shared((num_sequences + 1,), "int32")
        lo = T.alloc_local((1,), "int32")
        hi = T.alloc_local((1,), "int32")
        seq = T.alloc_local((1,), "int32")
        first = T.alloc_local((1,), "int32")
        values = T.alloc_shared((chunk_size, head_tile), "float32")
        prefix = T.alloc_shared((head_tile,), "float32")
        rate = T.alloc_shared((head_tile,), "float32")
        shift = T.alloc_shared((head_tile,), "float32")

        tiling.cumsum_offsets(offsets, tile_cum)
        if chunk < tile_cum[num_sequences]:
            tiling.decode(chunk, tile_cum, lo, hi, seq, first)
            start = T.cast(offsets[seq[0]], "int32") + first[0]
            end = T.cast(offsets[seq[0] + 1], "int32")
            if gate_in_kernel:
                for lane in T.Parallel(head_tile):
                    if slab * head_tile + lane < head:
                        rate[lane] = -T.exp(a_log[slab * head_tile + lane])
                        shift[lane] = dt_bias[slab * head_tile + lane]
            for row, lane in T.Parallel(chunk_size, head_tile):
                head_id = slab * head_tile + lane
                values[row, lane] = 0.0
                if start + row < end and head_id < head:
                    raw = T.cast(g[0, start + row, head_id], "float32")
                    if gate_in_kernel:
                        values[row, lane] = rate[lane] * softplus(raw + shift[lane])
                    else:
                        values[row, lane] = raw
            for lane in T.Parallel(head_tile):
                prefix[lane] = 0.0
            for row in T.Serial(chunk_size):
                for lane in T.Parallel(head_tile):
                    prefix[lane] = prefix[lane] + values[row, lane]
                    values[row, lane] = prefix[lane]
            for row, lane in T.Parallel(chunk_size, head_tile):
                head_id = slab * head_tile + lane
                if start + row < end and head_id < head:
                    out[0, start + row, head_id] = values[row, lane]

    if gate_in_kernel:

        @T.prim_func
        def main(
            g: token_tensor(shape, g_stride, dtype),
            offsets: T.Tensor((num_sequences + 1,), offsets_dtype),
            a_log: T.Tensor((head,), "float32"),
            dt_bias: T.Tensor((head,), "float32"),
            out: T.Tensor(shape, "float32"),
        ):
            with T.Kernel(num_chunks, slabs, threads=128) as (chunk, slab):
                accumulate(chunk, slab, g, offsets, a_log, dt_bias, out)

    else:

        @T.prim_func
        def main(
            g: token_tensor(shape, g_stride, dtype),
            offsets: T.Tensor((num_sequences + 1,), offsets_dtype),
            out: T.Tensor(shape, "float32"),
        ):
            with T.Kernel(num_chunks, slabs, threads=128) as (chunk, slab):
                accumulate(chunk, slab, g, offsets, None, None, out)

    return main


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
    k_stride: int | None = None,
    beta_stride: int | None = None,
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

    # Recurrent heads sharing one key head. The solve reads the key at head ``hid // group``
    # rather than against a key widened to the recurrent head count, which would cross
    # memory once per recurrent head instead of once per key head.
    group = head // key_head
    tiling = GroupTiling(num_sequences, chunk_size)
    # Rows of one length put a chunk's bounds within reach of arithmetic. Read from the
    # offsets instead, a block waits out a load before it can address anything.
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
    # A build that does not normalize never writes this tensor, and the host hands it one
    # token so the allocation carries no cost.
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
            k: token_tensor((1, total_tokens, key_head, dim_k), k_stride, dtype),
            g: T.Tensor([1, total_tokens, head], "float32"),
            beta: token_tensor((1, total_tokens, head), beta_stride, dtype),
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
                k0 = T.alloc_shared([block_c, block_k], dtype)
                k1 = T.alloc_shared([block_c, block_k], dtype)
                k2 = T.alloc_shared([block_c, block_k], dtype)
                k3 = T.alloc_shared([block_c, block_k], dtype)
                k0_left = T.alloc_shared([block_c, block_k], dtype)
                k1_left = T.alloc_shared([block_c, block_k], dtype)
                k2_left = T.alloc_shared([block_c, block_k], dtype)
                k3_left = T.alloc_shared([block_c, block_k], dtype)
                k0_right = T.alloc_shared([block_c, block_k], dtype)
                k1_right = T.alloc_shared([block_c, block_k], dtype)
                k2_right = T.alloc_shared([block_c, block_k], dtype)
                k3_right = T.alloc_shared([block_c, block_k], dtype)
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
                tmp = T.alloc_fragment([block_c, block_c], accum_dtype)

                if uniform_seq_len:
                    row = cid // chunks_per_sequence * uniform_seq_len
                    base = row + cid % chunks_per_sequence * chunk_size
                    end = row + uniform_seq_len
                else:
                    tiling.cumsum_offsets(cu_seqlens, tile_cum)
                    # The grid covers the most chunks the offsets can describe; a block
                    # past their count repeats the last one and writes its own bytes.
                    last = tile_cum[num_sequences] - 1
                    tiling.decode(T.min(cid, last), tile_cum, lo, hi, seq, first)
                    base = T.cast(cu_seqlens[seq[0]], "int32") + first[0]
                    end = T.cast(cu_seqlens[seq[0] + 1], "int32")
                # Recurrent head ``hid`` reads the key head it shares with its group.
                khid = hid // group
                # A row past its sequence's end repeats the last real row's accumulated
                # gate and takes a zero step size. Its row of the strictly lower matrix is
                # then zero, so its row of the inverse is the identity's and a chunk that
                # runs off the end is the same program as a whole one.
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

                for kt in T.Serial(dim_k // block_k):
                    koff = kt * block_k
                    # A chunk lying whole inside its sequence stages the four sub-blocks as
                    # contiguous runs the copy engine can issue ahead. Only a sequence's
                    # last chunk reads rows that are not all its own, and it clamps the row
                    # index instead, which costs that one chunk the pipelined copy.
                    if base + block_t <= end:
                        T.async_copy(k[0, base : base + block_c, khid, koff : koff + block_k], k0)
                        T.async_copy(
                            k[0, base + block_c : base + 2 * block_c, khid, koff : koff + block_k],
                            k1,
                        )
                        T.async_copy(
                            k[
                                0,
                                base + 2 * block_c : base + 3 * block_c,
                                khid,
                                koff : koff + block_k,
                            ],
                            k2,
                        )
                        T.async_copy(
                            k[
                                0,
                                base + 3 * block_c : base + 4 * block_c,
                                khid,
                                koff : koff + block_k,
                            ],
                            k3,
                        )
                        T.ptx_wait_group(0)
                    else:
                        for t, d in T.Parallel(block_c, block_k):
                            k0[t, d] = k[0, T.min(base + t, end - 1), khid, koff + d]
                            k1[t, d] = k[0, T.min(base + block_c + t, end - 1), khid, koff + d]
                            k2[t, d] = k[0, T.min(base + 2 * block_c + t, end - 1), khid, koff + d]
                            k3[t, d] = k[0, T.min(base + 3 * block_c + t, end - 1), khid, koff + d]
                    T.sync_threads()

                    T.copy(k0, k0_left)
                    T.copy(k1, k1_left)
                    T.copy(k2, k2_left)
                    T.copy(k3, k3_left)
                    T.copy(k0, k0_right)
                    T.copy(k1, k1_right)
                    T.copy(k2, k2_right)
                    T.copy(k3, k3_right)
                    T.sync_threads()
                    T.gemm(k0_left, k0_right, G00, transpose_B=True)
                    T.gemm(k1_left, k0_right, G10, transpose_B=True)
                    T.gemm(k1_left, k1_right, G11, transpose_B=True)
                    T.gemm(k2_left, k0_right, G20, transpose_B=True)
                    T.gemm(k2_left, k1_right, G21, transpose_B=True)
                    T.gemm(k2_left, k2_right, G22, transpose_B=True)
                    T.gemm(k3_left, k0_right, G30, transpose_B=True)
                    T.gemm(k3_left, k1_right, G31, transpose_B=True)
                    T.gemm(k3_left, k2_right, G32, transpose_B=True)
                    T.gemm(k3_left, k3_right, G33, transpose_B=True)

                if l2norm:
                    # A row's sum of squares is already on the Gram matrix's diagonal, so
                    # normalizing the key costs this solve no pass and no reduction: the
                    # Gram matrix of the normalized key is this one scaled by the outer
                    # product of the two rows' reciprocal norms.
                    for i, j in T.Parallel(block_c, block_c):
                        if i == j:
                            rnorm_s[i] = T.rsqrt(G00[i, j] + L2NORM_EPS)
                            rnorm_s[block_c + i] = T.rsqrt(G11[i, j] + L2NORM_EPS)
                            rnorm_s[2 * block_c + i] = T.rsqrt(G22[i, j] + L2NORM_EPS)
                            rnorm_s[3 * block_c + i] = T.rsqrt(G33[i, j] + L2NORM_EPS)
                    T.sync_threads()
                    # The two later passes stage this key again and cannot reach its Gram
                    # matrix, so the norm they would each reduce for themselves is handed
                    # on here. One recurrent head per group writes it.
                    if hid % group == 0:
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

                # Each diagonal block's inverse X solves X = I + a X, a being the block's
                # negated strictly lower part, one row after another. A lane carries two
                # adjacent columns of one block in float32 registers; they share each row of
                # a, and each column sums odd and even terms apart to shorten its chain.
                x0 = T.alloc_local([block_c], accum_dtype)
                x1 = T.alloc_local([block_c], accum_dtype)
                lane = T.get_thread_binding()
                blk = lane // (block_c // 2)
                col = lane % (block_c // 2) * 2
                # Diagonal blocks sit at 0, 2, 5 and 9 of the packed lower triangle.
                diag = blk * (blk + 3) // 2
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

                # The (2, 0) block needs the original (2, 1) block. Consume it
                # before overwriting a_s[4] with the inverse's (2, 1) block.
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
                    if base + i < end:
                        A[0, base + i, hid, j] = T.cast(i_s[0, i, j], dtype)
                        A[0, base + i, hid, block_c + j] = T.cast(0, dtype)
                        A[0, base + i, hid, 2 * block_c + j] = T.cast(0, dtype)
                        A[0, base + i, hid, 3 * block_c + j] = T.cast(0, dtype)
                    if base + block_c + i < end:
                        A[0, base + block_c + i, hid, j] = T.cast(a_s[1, i, j], dtype)
                        A[0, base + block_c + i, hid, block_c + j] = T.cast(i_s[1, i, j], dtype)
                        A[0, base + block_c + i, hid, 2 * block_c + j] = T.cast(0, dtype)
                        A[0, base + block_c + i, hid, 3 * block_c + j] = T.cast(0, dtype)
                    if base + 2 * block_c + i < end:
                        A[0, base + 2 * block_c + i, hid, j] = T.cast(a_s[3, i, j], dtype)
                        A[0, base + 2 * block_c + i, hid, block_c + j] = T.cast(a_s[4, i, j], dtype)
                        A[0, base + 2 * block_c + i, hid, 2 * block_c + j] = T.cast(
                            i_s[2, i, j], dtype
                        )
                        A[0, base + 2 * block_c + i, hid, 3 * block_c + j] = T.cast(0, dtype)
                    if base + 3 * block_c + i < end:
                        A[0, base + 3 * block_c + i, hid, j] = T.cast(a_s[6, i, j], dtype)
                        A[0, base + 3 * block_c + i, hid, block_c + j] = T.cast(a_s[7, i, j], dtype)
                        A[0, base + 3 * block_c + i, hid, 2 * block_c + j] = T.cast(
                            a_s[8, i, j], dtype
                        )
                        A[0, base + 3 * block_c + i, hid, 3 * block_c + j] = T.cast(
                            i_s[3, i, j], dtype
                        )

        return prefill_blocksolve_A_bthd_tl

    return _func(32)
