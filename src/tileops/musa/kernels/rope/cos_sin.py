"""Dense NeoX rotation with vectorized register loads and stores."""

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache

DENSE_ROPE_VECTOR = 4
PARTIAL_ROPE_VECTOR = 8


@target_cache(maxsize=64)
def dense_partial_rows(heads, width, half, threads):
    batch = T.dynamic("batch")
    tokens = T.dynamic("tokens")
    vector = PARTIAL_ROPE_VECTOR
    slots = half // vector
    units = heads * slots
    row_tile = threads // units
    tail_vectors = (width - 2 * half) // vector
    shape = (batch, tokens, heads, width)

    @T.prim_func
    def rotate(
        source: T.Tensor(shape, "bfloat16"),
        cosine: T.Tensor((tokens, half), "float32"),
        sine: T.Tensor((tokens, half), "float32"),
        output: T.Tensor(shape, "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(tokens, row_tile), batch, threads=threads) as (block, sequence):
            unit = T.get_thread_binding()
            token = block * row_tile + unit // units
            if unit < row_tile * units and token < tokens:
                head = unit // slots % heads
                col = unit % slots * vector
                low = T.alloc_local((vector,), "bfloat16")
                high = T.alloc_local((vector,), "bfloat16")
                cs = T.alloc_local((vector,), "float32")
                sn = T.alloc_local((vector,), "float32")
                for lane in T.vectorized(vector):
                    low[lane] = source[sequence, token, head, col + lane]
                for lane in T.vectorized(vector):
                    high[lane] = source[sequence, token, head, col + half + lane]
                for lane in T.vectorized(vector):
                    cs[lane] = cosine[token, col + lane]
                for lane in T.vectorized(vector):
                    sn[lane] = sine[token, col + lane]
                for lane in T.unroll(vector):
                    lo = T.Cast("float32", low[lane])
                    hi = T.Cast("float32", high[lane])
                    low[lane] = T.Cast("bfloat16", lo * cs[lane] - hi * sn[lane])
                    high[lane] = T.Cast("bfloat16", hi * cs[lane] + lo * sn[lane])
                for lane in T.vectorized(vector):
                    output[sequence, token, head, col + lane] = low[lane]
                for lane in T.vectorized(vector):
                    output[sequence, token, head, col + half + lane] = high[lane]
                for part in T.unroll(T.ceildiv(tail_vectors, slots)):
                    if part * slots + unit % slots < tail_vectors:
                        for lane in T.vectorized(vector):
                            tail = (part + 2) * half + col + lane
                            output[sequence, token, head, tail] = source[
                                sequence, token, head, tail
                            ]

    return tilelang.compile(
        rotate,
        out_idx=[3],
        target="musa",
        compile_flags=["-ffp-contract=off"],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
    )


@target_cache(maxsize=64)
def dense_rope_rows(heads, half, threads):
    batch = T.dynamic("batch")
    tokens = T.dynamic("tokens")
    vector = DENSE_ROPE_VECTOR
    slots = half // vector
    groups = (heads + 1) // 2
    units = groups * slots
    shape = (batch, tokens, heads, 2 * half)

    @T.prim_func
    def rotate(
        source: T.Tensor(shape, "bfloat16"),
        cosine: T.Tensor((tokens, half), "float32"),
        sine: T.Tensor((tokens, half), "float32"),
        output: T.Tensor(shape, "bfloat16"),
    ):
        with T.Kernel(tokens, batch, threads=threads) as (token, sequence):
            unit = T.get_thread_binding()
            if unit < units:
                col = unit % slots * vector
                group = unit // slots
                low = T.alloc_local((2, vector), "bfloat16")
                high = T.alloc_local((2, vector), "bfloat16")
                cs = T.alloc_local((vector,), "float32")
                sn = T.alloc_local((vector,), "float32")
                for part in T.unroll(2):
                    head = part * groups + group
                    if head < heads:
                        for lane in T.vectorized(vector):
                            low[part, lane] = source[sequence, token, head, col + lane]
                        for lane in T.vectorized(vector):
                            high[part, lane] = source[sequence, token, head, col + half + lane]
                for lane in T.vectorized(vector):
                    cs[lane] = cosine[token, col + lane]
                for lane in T.vectorized(vector):
                    sn[lane] = sine[token, col + lane]
                for part in T.unroll(2):
                    head = part * groups + group
                    if head < heads:
                        for lane in T.unroll(vector):
                            lo = T.Cast("float32", low[part, lane])
                            hi = T.Cast("float32", high[part, lane])
                            low[part, lane] = T.Cast("bfloat16", lo * cs[lane] - hi * sn[lane])
                            high[part, lane] = T.Cast("bfloat16", hi * cs[lane] + lo * sn[lane])
                        for lane in T.vectorized(vector):
                            output[sequence, token, head, col + lane] = low[part, lane]
                        for lane in T.vectorized(vector):
                            output[sequence, token, head, col + half + lane] = high[part, lane]

    return tilelang.compile(
        rotate,
        out_idx=[3],
        target="musa",
        compile_flags=["-ffp-contract=off"],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
    )
