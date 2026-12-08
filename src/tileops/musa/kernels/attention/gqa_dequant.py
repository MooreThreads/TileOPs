import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def gqa_dequant(batch, seq_q, seq_kv, heads, heads_kv, dim, dtype):
    q_size = batch * seq_q * heads * dim
    kv_size = batch * seq_kv * heads_kv * dim
    group = heads // heads_kv

    @tilelang.jit(out_idx=[6, 7, 8])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((q_size,), "float8_e4m3fn"),
            k: T.Tensor((kv_size,), "float8_e4m3fn"),
            v: T.Tensor((kv_size,), "float8_e4m3fn"),
            q_scale: T.Tensor((batch, heads_kv), "float32"),
            k_scale: T.Tensor((batch, heads_kv), "float32"),
            v_scale: T.Tensor((batch, heads_kv), "float32"),
            q_out: T.Tensor((q_size,), dtype),
            k_out: T.Tensor((kv_size,), dtype),
            v_out: T.Tensor((kv_size,), dtype),
        ):
            with T.Kernel(T.ceildiv(max(q_size, kv_size), 128), threads=128) as block:
                for thread in T.Parallel(128):
                    index = block * 128 + thread
                    if index < q_size:
                        q_batch = index // (seq_q * heads * dim)
                        q_group = (index // dim) % heads // group
                        q_out[index] = T.cast(
                            T.cast(q[index], "float32") * q_scale[q_batch, q_group], dtype
                        )
                    if index < kv_size:
                        kv_batch = index // (seq_kv * heads_kv * dim)
                        kv_head = (index // dim) % heads_kv
                        k_out[index] = T.cast(
                            T.cast(k[index], "float32") * k_scale[kv_batch, kv_head], dtype
                        )
                        v_out[index] = T.cast(
                            T.cast(v[index], "float32") * v_scale[kv_batch, kv_head], dtype
                        )

        return main

    return build()
