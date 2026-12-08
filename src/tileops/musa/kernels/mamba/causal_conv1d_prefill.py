"""Direct dilated prefill with a stream-ordered state commit on MUSA."""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E
from tileops._kernels.elementwise._division import approx_fdiv


@tilelang.jit(out_idx=[], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def convolve(
    dim,
    width,
    dilation,
    stride,
    state_len,
    dtype,
    weight_dtype,
    has_bias,
    has_init,
    pooled,
    silu,
    threads,
    vec,
    rows,
):
    total, batch, pool = T.dynamic("total"), T.dynamic("batch"), T.dynamic("pool")
    channels = threads * vec
    strips = T.ceildiv(dim, channels)
    span = (width - 1) * dilation

    @T.prim_func
    def main(
        x: T.StridedTensor((total, dim), (stride, 1), dtype),
        weight: T.Tensor((dim, width), weight_dtype),
        state: T.Tensor((pool, dim, state_len), dtype),
        cuts: T.Tensor((batch + 1,), "int32"),
        bias: T.Tensor((dim,), weight_dtype),
        flags: T.Tensor((batch,), "uint8"),
        slots: T.Tensor((batch,), "int32"),
        y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(T.ceildiv(total, rows) * strips, threads=threads) as block:
            lane = T.get_thread_binding()
            column = block % strips * channels + lane * vec
            first = block // strips * rows
            weights = T.alloc_local((width, vec), "float32")
            values = T.alloc_local((vec,), dtype)
            sums = T.alloc_local((vec,), "float32")
            output = T.alloc_local((vec,), dtype)
            seq = T.alloc_var("int32")
            hi = T.alloc_var("int32")
            end = T.alloc_var("int32")
            start = T.alloc_var("int32")
            slot = T.alloc_var("int32")
            seq = 0
            hi = batch - 1
            while seq < hi:
                mid = (seq + hi + 1) // 2
                if cuts[mid] <= first:
                    seq = mid
                else:
                    hi = mid - 1
            start = cuts[seq]
            end = cuts[seq + 1]
            slot = slots[seq] if pooled else seq
            if column < dim:
                for tap in T.unroll(width):
                    for item in T.unroll(vec):
                        weights[tap, item] = T.cast(weight[column + item, tap], "float32")
                for row in T.serial(rows):
                    token = first + row
                    if token < total:
                        if token >= end:
                            while token >= end:
                                seq = seq + 1
                                end = cuts[seq + 1]
                            start = cuts[seq]
                            slot = slots[seq] if pooled else seq
                        for item in T.unroll(vec):
                            sums[item] = T.float32(0)
                        if slot >= 0:
                            for tap in T.unroll(width):
                                source = token + tap * dilation - span
                                if source >= start:
                                    for item in T.vectorized(vec):
                                        values[item] = x[source, column + item]
                                else:
                                    for item in T.unroll(vec):
                                        values[item] = T.cast(0, dtype)
                                    if has_init and flags[seq] != 0:
                                        for item in T.unroll(vec):
                                            values[item] = state[
                                                slot, column + item, source - start + span
                                            ]
                                for item in T.unroll(vec):
                                    sums[item] += (
                                        T.cast(values[item], "float32") * weights[tap, item]
                                    )
                            if has_bias:
                                for item in T.unroll(vec):
                                    sums[item] += T.cast(bias[column + item], "float32")
                            if silu:
                                for item in T.unroll(vec):
                                    value = sums[item]
                                    sums[item] = approx_fdiv(
                                        value, T.float32(1) + T.exp2(-value * T.float32(LOG2E))
                                    )
                        for item in T.unroll(vec):
                            output[item] = T.cast(sums[item], dtype)
                        for item in T.vectorized(vec):
                            y[token, column + item] = output[item]

    return main


@tilelang.jit(out_idx=[], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def advance(dim, span, stride, state_len, dtype, has_init, pooled):
    total, batch, pool = T.dynamic("total"), T.dynamic("batch"), T.dynamic("pool")
    threads = 128
    strips = T.ceildiv(dim, threads)

    @T.prim_func
    def main(
        x: T.StridedTensor((total, dim), (stride, 1), dtype),
        state: T.Tensor((pool, dim, state_len), dtype),
        cuts: T.Tensor((batch + 1,), "int32"),
        flags: T.Tensor((batch,), "uint8"),
        slots: T.Tensor((batch,), "int32"),
    ):
        with T.Kernel(batch * strips, threads=threads) as block:
            seq = block // strips
            column = block % strips * threads + T.get_thread_binding()
            start, end = cuts[seq], cuts[seq + 1]
            slot = slots[seq] if pooled else seq
            tail = T.alloc_local((span,), dtype)
            if column < dim and slot >= 0 and start < end:
                for pos in T.unroll(span):
                    token = end - span + pos
                    if token >= start:
                        tail[pos] = x[token, column]
                    else:
                        tail[pos] = T.cast(0, dtype)
                        if has_init and flags[seq] != 0:
                            tail[pos] = state[slot, column, end - start + pos]
                for pos in T.unroll(span):
                    state[slot, column, pos] = tail[pos]

    return main
