"""Prepare dense GDN chunks using one shared gate value per row."""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.linear_attention.chunk_plan import CHUNK_SIZE


@tilelang.jit(
    out_idx=[-6, -5, -4, -3, -2, -1],
    target="musa",
    compile_flags=["-O3", "-DENABLE_BF16", "--use_fast_math"],
)
def dense_head_prepare(batch, seq_len, heads, value_heads, dim, scale, dtype):
    block = CHUNK_SIZE
    chunks_per_seq = (seq_len + block - 1) // block
    total = batch * seq_len
    chunk_bound = GroupTiling(batch, block).tile_upper_bound(total)
    group = value_heads // heads
    qk_shape = (1, total, heads, dim)
    value_shape = (1, total, value_heads, dim)
    head_shape = (1, total, value_heads)
    matrix_shape = (1, total, value_heads, block)
    accum = "float32"

    @T.prim_func
    def main(
        q: T.Tensor(qk_shape, dtype),
        k: T.Tensor(qk_shape, dtype),
        v: T.Tensor(value_shape, dtype),
        gate: T.Tensor(head_shape, accum),
        beta: T.Tensor(head_shape, dtype),
        _offsets: T.Tensor((batch + 1,), "int64"),
        inverse: T.Tensor(matrix_shape, dtype),
        w: T.Tensor(value_shape, dtype),
        u: T.Tensor(value_shape, dtype),
        qg: T.Tensor(value_shape, dtype),
        kg: T.Tensor(value_shape, dtype),
        attention: T.Tensor(matrix_shape, dtype),
        decay: T.Tensor((chunk_bound, value_heads, dim), accum),
    ):
        with T.Kernel(batch * chunks_per_seq, value_heads, threads=128) as (chunk, head):
            offset = (chunk % chunks_per_seq) * block
            start = (chunk // chunks_per_seq) * seq_len + offset
            rows = T.min(block, seq_len - offset)
            qk_head = head // group
            q_tile = T.alloc_shared((block, dim), dtype)
            k_tile = T.alloc_shared((block, dim), dtype)
            rhs = T.alloc_shared((block, dim), dtype)
            inv = T.alloc_shared((block, block), dtype)
            prefix = T.alloc_shared((block,), accum)
            forward = T.alloc_shared((block,), accum)
            backward = T.alloc_shared((block,), accum)
            update = T.alloc_shared((block,), accum)
            local_attention = T.alloc_fragment((block, block), accum)
            product = T.alloc_fragment((block, dim), accum)

            last = gate[0, start + rows - 1, head] * LOG2E
            for row in T.Parallel(block):
                row_prefix = gate[0, start + T.min(row, rows - 1), head] * LOG2E
                prefix[row] = row_prefix
                forward[row] = T.exp2(row_prefix)
                backward[row] = T.exp2(last - row_prefix)
                update[row] = T.if_then_else(
                    row < rows, T.cast(beta[0, start + row, head], accum), 0.0
                )

            for row, col in T.Parallel(block, dim):
                q_tile[row, col] = T.cast(
                    T.if_then_else(
                        row < rows, T.cast(q[0, start + row, qk_head, col], accum) * scale, 0.0
                    ),
                    dtype,
                )
                k_tile[row, col] = T.if_then_else(
                    row < rows, k[0, start + row, qk_head, col], T.cast(0, dtype)
                )
            for row, col in T.Parallel(block, block):
                inv[row, col] = T.if_then_else(
                    row < rows, inverse[0, start + row, head, col], T.cast(0, dtype)
                )

            T.clear(local_attention)
            T.gemm(q_tile, k_tile, local_attention, transpose_B=True)
            for row, col in T.Parallel(block, block):
                if row < rows:
                    attention[0, start + row, head, col] = T.cast(
                        T.if_then_else(
                            col <= row,
                            local_attention[row, col] * T.exp2(prefix[row] - prefix[col]),
                            0.0,
                        ),
                        dtype,
                    )

            for row, col in T.Parallel(block, dim):
                key = T.cast(k_tile[row, col], accum)
                rhs[row, col] = T.cast(key * forward[row] * update[row], dtype)
                if row < rows:
                    qg[0, start + row, head, col] = T.cast(
                        T.cast(q_tile[row, col], accum) * forward[row], dtype
                    )
                    kg[0, start + row, head, col] = T.cast(key * backward[row], dtype)
            for col in T.Parallel(dim):
                decay[chunk, head, col] = T.exp2(last)

            T.clear(product)
            T.gemm(inv, rhs, product)
            for row, col in T.Parallel(block, dim):
                if row < rows:
                    w[0, start + row, head, col] = T.cast(product[row, col], dtype)
                value = T.if_then_else(row < rows, T.cast(v[0, start + row, head, col], accum), 0.0)
                rhs[row, col] = T.cast(value * update[row], dtype)

            T.clear(product)
            T.gemm(inv, rhs, product)
            for row, col in T.Parallel(block, dim):
                if row < rows:
                    u[0, start + row, head, col] = T.cast(product[row, col], dtype)

    return main
