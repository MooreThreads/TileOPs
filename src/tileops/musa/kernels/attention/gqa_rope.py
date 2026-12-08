import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def gqa_rope(batch, heads, heads_kv, seq_q, seq_kv, dim, positions, rotary_dim, layout, dtype):
    half = rotary_dim // 2
    q_rows = batch * seq_q * heads
    k_rows = batch * seq_kv * heads_kv
    q_pairs = q_rows * half
    k_pairs = k_rows * half
    tail = dim - rotary_dim
    q_tail = q_rows * tail
    k_tail = k_rows * tail
    size = max(q_pairs, k_pairs, q_tail, k_tail)

    @tilelang.jit(out_idx=[4, 5])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((q_rows * dim,), dtype),
            k: T.Tensor((k_rows * dim,), dtype),
            cos: T.Tensor((positions, half), dtype),
            sin: T.Tensor((positions, half), dtype),
            q_out: T.Tensor((q_rows * dim,), dtype),
            k_out: T.Tensor((k_rows * dim,), dtype),
        ):
            with T.Kernel(T.ceildiv(size, 128), threads=128) as block:
                for thread in T.Parallel(128):
                    index = block * 128 + thread
                    if index < q_pairs:
                        row, freq = index // half, index % half
                        seq = (row // heads) % seq_q + seq_kv - seq_q
                        first = freq if layout == "neox" else 2 * freq
                        second = freq + half if layout == "neox" else 2 * freq + 1
                        left = T.cast(q[row * dim + first], "float32")
                        right = T.cast(q[row * dim + second], "float32")
                        cosine, sine = (
                            T.cast(cos[seq, freq], "float32"),
                            T.cast(sin[seq, freq], "float32"),
                        )
                        q_out[row * dim + first] = T.cast(left * cosine - right * sine, dtype)
                        q_out[row * dim + second] = T.cast(right * cosine + left * sine, dtype)
                    if index < k_pairs:
                        row, freq = index // half, index % half
                        seq = (row // heads_kv) % seq_kv
                        first = freq if layout == "neox" else 2 * freq
                        second = freq + half if layout == "neox" else 2 * freq + 1
                        left = T.cast(k[row * dim + first], "float32")
                        right = T.cast(k[row * dim + second], "float32")
                        cosine, sine = (
                            T.cast(cos[seq, freq], "float32"),
                            T.cast(sin[seq, freq], "float32"),
                        )
                        k_out[row * dim + first] = T.cast(left * cosine - right * sine, dtype)
                        k_out[row * dim + second] = T.cast(right * cosine + left * sine, dtype)
                    if tail > 0:
                        if index < q_tail:
                            offset = (index // tail) * dim + rotary_dim + index % tail
                            q_out[offset] = q[offset]
                        if index < k_tail:
                            offset = (index // tail) * dim + rotary_dim + index % tail
                            k_out[offset] = k[offset]

        return main

    return build()
