"""MUSA SSD chunk scan for aligned operands with fused causal weights."""

import tilelang
from tilelang.musa import language as T

from tileops._kernels.constants import LOG2E


@tilelang.jit(out_idx=[-1], pass_configs={"tl.disable_index_type_promotion": True})
def musa_fused_chunk_scan(
    batch,
    chunks,
    length,
    heads,
    width,
    state,
    groups,
    dtype,
    block_l,
    block_p,
    block_n,
    block_s,
    threads,
    num_stages,
):
    tokens = chunks * length
    p_tiles = width // block_p

    @T.prim_func
    def main(
        x: T.Tensor((batch, tokens, heads, width), dtype),
        cb: T.Tensor((batch, chunks, groups, length, length), dtype),
        decay: T.Tensor((batch, heads, chunks, length), "float32"),
        coeff: T.Tensor((batch, tokens, groups, state), dtype),
        prev: T.Tensor((batch, chunks, heads, width, state), "float32"),
        dt: T.Tensor((batch, heads, chunks, length), dtype),
        out: T.Tensor((batch, tokens, heads, width), "float32"),
    ):
        with T.Kernel(length // block_l * p_tiles, batch * chunks, heads, threads=threads) as (
            tile,
            bc,
            head,
        ):
            batch_id = bc // chunks
            chunk = bc % chunks
            group = head // (heads // groups)
            start = chunk * length
            row = tile // p_tiles * block_l
            col = tile % p_tiles * block_p
            coeff_tile = T.alloc_shared((block_l, block_n), dtype)
            state_tile = T.alloc_shared((block_p, block_n), dtype)
            acc = T.alloc_fragment((block_l, block_p), "float32")
            T.clear(acc)
            for panel in T.serial(state // block_n):
                coord = panel * block_n
                T.copy(
                    coeff[
                        batch_id,
                        start + row : start + row + block_l,
                        group,
                        coord : coord + block_n,
                    ],
                    coeff_tile,
                )
                for pp, nn in T.Parallel(block_p, block_n):
                    state_tile[pp, nn] = T.cast(
                        prev[batch_id, chunk, head, col + pp, coord + nn], dtype
                    )
                T.gemm(coeff_tile, state_tile, acc, transpose_B=True)
            for ll, pp in T.Parallel(block_l, block_p):
                acc[ll, pp] *= T.exp2(decay[batch_id, head, chunk, row + ll] * LOG2E)
            weights = T.alloc_shared((block_l, block_s), dtype)
            signal = T.alloc_shared((block_s, block_p), dtype)
            for panel in T.serial(T.ceildiv(row + block_l, block_s)):
                source = panel * block_s
                T.async_copy(
                    x[
                        batch_id,
                        start + source : start + source + block_s,
                        head,
                        col : col + block_p,
                    ],
                    signal,
                )
                for ll, ss in T.Parallel(block_l, block_s):
                    query = row + ll
                    key = source + ss
                    d_query = decay[batch_id, head, chunk, query]
                    d_key = decay[batch_id, head, chunk, key]
                    val = T.cast(cb[batch_id, chunk, group, query, key], "float32")
                    factor = T.exp2((d_query - d_key) * LOG2E)
                    delta = T.cast(dt[batch_id, head, chunk, key], "float32")
                    weights[ll, ss] = T.if_then_else(
                        key <= query, T.cast(val * factor * delta, dtype), T.cast(0, dtype)
                    )
                T.ptx_wait_group(0)
                T.gemm(weights, signal, acc)
            T.copy(
                acc, out[batch_id, start + row : start + row + block_l, head, col : col + block_p]
            )

    return main
