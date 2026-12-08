import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def dh_walk_tl(batch, head, seq_len, chunk_size, dim_k, dim_v, dtype):
    """Reverse scan with FP32 carry and the terminal zero peeled out of the recurrence."""
    chunks = seq_len // chunk_size

    @tilelang.jit(
        target="musa",
        out_idx=[-1],
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False},
    )
    def build(block_v, stages, threads):
        @T.prim_func
        def dh_walk_kernel(
            neg_wk: T.Tensor((batch, head, chunks, dim_k, dim_k), dtype),
            dh_local: T.Tensor((batch, head, chunks, dim_k, dim_v), "float32"),
            dh: T.Tensor((batch, head, chunks, dim_v, dim_k), dtype),
        ):
            with T.Kernel(dim_v // block_v, batch, head, threads=threads) as (vb, bb, hh):
                carry = T.alloc_fragment((dim_k, block_v), "float32")
                rounded = T.alloc_shared((dim_k, block_v), dtype)
                op_s = T.alloc_shared((dim_k, dim_k), dtype)
                local_s = T.alloc_shared((dim_k, block_v), "float32")
                start = vb * block_v

                for value, key in T.Parallel(block_v, dim_k):
                    dh[bb, hh, chunks - 1, start + value, key] = T.cast(0, dtype)
                if chunks > 1:
                    for key, value in T.Parallel(dim_k, block_v):
                        carry[key, value] = dh_local[bb, hh, chunks - 1, key, start + value]

                    for step in T.Pipelined(chunks - 2, num_stages=stages):
                        chunk = chunks - 2 - step
                        T.copy(neg_wk[bb, hh, chunk, :, :], op_s, disable_tma=True)
                        T.copy(
                            dh_local[bb, hh, chunk, :, start : start + block_v],
                            local_s,
                            disable_tma=True,
                        )
                        for key, value in T.Parallel(dim_k, block_v):
                            current = T.cast(carry[key, value], dtype)
                            rounded[key, value] = current
                            dh[bb, hh, chunk, start + value, key] = current
                            carry[key, value] += local_s[key, value]
                        T.gemm(op_s, rounded, carry)

                    for key, value in T.Parallel(dim_k, block_v):
                        dh[bb, hh, 0, start + value, key] = T.cast(carry[key, value], dtype)

        return dh_walk_kernel

    return build
