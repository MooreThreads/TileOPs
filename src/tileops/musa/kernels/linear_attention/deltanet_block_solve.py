import tilelang
import tilelang.language as T

from tileops._kernels.grouped_tiling import GroupTiling
from tileops.musa.kernels.linear_attention.kda.inverse import _diagonal_program


def block_solve_program(call, num_sequences, offsets_dtype):
    total = call.batch * call.seq_len
    heads = call.value_heads
    key_heads = call.heads
    dim = call.dim_k
    dtype = str(call.dtype).removeprefix("torch.")
    offsets_type = str(offsets_dtype).removeprefix("torch.")
    norm_tokens = total if call.l2norm else 1
    tiling = GroupTiling(num_sequences, 64)
    chunks = tiling.tile_upper_bound(total)
    group = heads // key_heads
    diagonal = _diagonal_program(
        chunk_size=64, block_size=16, dtype=dtype, output_offset=0, idle=None
    )

    @tilelang.jit(
        out_idx=[], pass_configs={"tl.disable_warp_specialized": True, "tl.disable_tma_lower": True}
    )
    def build(threads):
        @T.prim_func
        def main(
            key: T.Tensor((1, total, key_heads, dim), dtype),
            gate: T.Tensor((1, total, heads), "float32"),
            beta: T.Tensor((1, total, heads), dtype),
            offsets: T.Tensor((num_sequences + 1,), offsets_type),
            inverse: T.Tensor((1, total, heads, 64), dtype),
            key_norm: T.Tensor((1, norm_tokens, key_heads), "float32"),
        ):
            with T.Kernel(chunks, heads, threads=threads) as (cid, head):
                cum = T.alloc_shared((num_sequences + 1,), "int32")
                lo = T.alloc_local((1,), "int32")
                hi = T.alloc_local((1,), "int32")
                seq = T.alloc_local((1,), "int32")
                first = T.alloc_local((1,), "int32")
                key_a = T.alloc_shared((64, dim), dtype)
                key_b = T.alloc_shared((64, dim), dtype)
                gram_shared = T.alloc_shared((64, 64), "float32")
                norm = T.alloc_shared((64,), "float32")
                betas = T.alloc_shared((64,), "float32")
                coeff_fp32 = T.alloc_shared((64, 64), "float32")
                coeff = T.alloc_shared((64, 64), dtype)
                inv = T.alloc_shared((64, 64), dtype)
                left = T.alloc_shared((64, 64), dtype)
                right = T.alloc_shared((64, 64), dtype)
                gram = T.alloc_fragment((64, 64), "float32")
                scratch = T.alloc_fragment((64, 64), "float32")
                tiling.cumsum_offsets(offsets, cum)
                live = cum[num_sequences]
                tiling.decode(T.min(cid, live - 1), cum, lo, hi, seq, first)
                base = T.cast(offsets[seq[0]], "int32") + first[0]
                rows = T.if_then_else(
                    cid < live, T.min(64, T.cast(offsets[seq[0] + 1], "int32") - base), 0
                )
                key_head = head // group
                for row, col in T.Parallel(64, dim):
                    value = T.if_then_else(
                        row < rows, key[0, base + row, key_head, col], T.cast(0, dtype)
                    )
                    key_a[row, col] = value
                    key_b[row, col] = value
                for row in T.Parallel(64):
                    betas[row] = T.if_then_else(
                        row < rows, T.cast(beta[0, base + row, head], "float32"), 0.0
                    )
                T.clear(gram)
                T.gemm(key_a, key_b, gram, transpose_B=True)
                T.copy(gram, gram_shared)
                for row in T.Parallel(64):
                    if call.l2norm:
                        norm[row] = T.rsqrt(gram_shared[row, row] + 0.000001)
                        if row < rows and head % group == 0:
                            key_norm[0, base + row, key_head] = norm[row]
                    else:
                        norm[row] = 1.0
                for row, col in T.Parallel(64, 64):
                    value = T.if_then_else(
                        (row > col) & (row < rows),
                        -betas[row] * gram_shared[row, col] * norm[row] * norm[col],
                        0.0,
                    )
                    coeff_fp32[row, col] = value
                    coeff[row, col] = T.cast(
                        T.if_then_else(row // 16 > col // 16, value, 0.0), dtype
                    )
                    inv[row, col] = T.cast(0, dtype)
                T.sync_threads()
                diagonal(coeff_fp32, inv, ())
                for row, col in T.Parallel(64, 64):
                    left[row, col] = coeff[row, col]
                    right[row, col] = inv[row, col]
                T.clear(scratch)
                T.gemm(left, right, scratch)
                for row, col in T.Parallel(64, 64):
                    coeff[row, col] = T.cast(scratch[row, col], dtype)
                for iteration in T.serial(2):
                    for row, col in T.Parallel(64, 64):
                        left[row, col] = inv[row, col]
                        right[row, col] = T.cast(
                            T.cast(coeff[row, col], "float32")
                            + T.if_then_else(row == col, 1.0, 0.0),
                            dtype,
                        )
                    T.clear(scratch)
                    T.gemm(left, right, scratch)
                    for row, col in T.Parallel(64, 64):
                        inv[row, col] = T.cast(scratch[row, col], dtype)
                    if iteration == 0:
                        for row, col in T.Parallel(64, 64):
                            left[row, col] = coeff[row, col]
                            right[row, col] = coeff[row, col]
                        T.clear(scratch)
                        T.gemm(left, right, scratch)
                        for row, col in T.Parallel(64, 64):
                            coeff[row, col] = T.cast(scratch[row, col], dtype)
                for row, col in T.Parallel(64, 64):
                    if row < rows:
                        inverse[0, base + row, head, col] = inv[row, col]

        return main

    return build(256)
