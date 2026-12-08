"""Register-window prefill for adjacent causal taps on MUSA.

The caller guarantees complete channel vectors and sorted cuts ending at the
token count. Each vector starts below ``dim``; each load and store stays within
the interior tile or the current sequence segment. History preceding a segment
comes from a checked state slot or from zeros.
"""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E
from tileops._kernels.elementwise._division import approx_fdiv


@tilelang.jit(
    out_idx=[],
    target="musa",
    compile_flags=["-O3", "-DENABLE_BF16"],
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
)
def register_window(
    dim, width, stride, state_len, dtype, has_bias, has_init, pooled, silu, threads, vector, rows
):
    total, batch, pool = T.dynamic("total"), T.dynamic("batch"), T.dynamic("pool")
    channels = threads * vector
    strips = T.ceildiv(dim, channels)
    span = width - 1

    @T.macro
    def emit(window, weights, bias_values, sums, output, token, column, row, y):
        for item in T.unroll(vector):
            sums[item] = 0.0
            for tap in T.unroll(width):
                sums[item] += T.cast(window[row + tap, item], "float32") * weights[tap, item]
            value = sums[item] + bias_values[item]
            if silu:
                output[item] = T.cast(
                    approx_fdiv(value, T.float32(1) + T.exp2(-value * T.float32(LOG2E))), dtype
                )
            else:
                output[item] = T.cast(value, dtype)
        for item in T.vectorized(vector):
            y[token, column + item] = output[item]

    @T.prim_func
    def main(
        x: T.StridedTensor((total, dim), (stride, 1), dtype),
        weight: T.Tensor((dim, width), dtype),
        state: T.Tensor((pool, dim, state_len), dtype),
        cuts: T.Tensor((batch + 1,), "int32"),
        bias: T.Tensor((dim,), dtype),
        flags: T.Tensor((batch,), "uint8"),
        slots: T.Tensor((batch,), "int32"),
        y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(strips * T.ceildiv(total, rows), threads=threads) as block:
            column = block % strips * channels + T.get_thread_binding() * vector
            first = block // strips * rows
            tile_end = T.min(first + rows, total)
            seq = T.alloc_var("int32")
            hi = T.alloc_var("int32")
            end = T.alloc_var("int32")
            next_token = T.alloc_var("int32")
            seq = 0
            hi = batch - 1
            while seq < hi:
                mid = seq + (hi - seq + 1) // 2
                if cuts[mid] <= first:
                    seq = mid
                else:
                    hi = mid - 1
            start = cuts[seq]
            end = cuts[seq + 1]
            window = T.alloc_local((rows + span, vector), dtype)
            history = T.alloc_local((width, vector), dtype)
            filter_values = T.alloc_local((vector * width,), dtype)
            weights = T.alloc_local((width, vector), "float32")
            bias_raw = T.alloc_local((vector,), dtype)
            bias_values = T.alloc_local((vector,), "float32")
            sums = T.alloc_local((vector,), "float32")
            output = T.alloc_local((vector,), dtype)
            if column < dim:
                if width == 4:
                    for packet in T.unroll(vector // 2):
                        for elem in T.vectorized(8):
                            filter_values[packet * 8 + elem] = weight[
                                column + packet * 2 + elem // 4, elem % 4
                            ]
                    if vector == 1:
                        for elem in T.vectorized(4):
                            filter_values[elem] = weight[column, elem]
                    for tap in T.unroll(width):
                        for item in T.unroll(vector):
                            weights[tap, item] = T.cast(
                                filter_values[item * width + tap], "float32"
                            )
                else:
                    for tap in T.unroll(width):
                        for item in T.unroll(vector):
                            weights[tap, item] = T.cast(weight[column + item, tap], "float32")
                if has_bias:
                    for item in T.vectorized(vector):
                        bias_raw[item] = bias[column + item]
                    for item in T.unroll(vector):
                        bias_values[item] = T.cast(bias_raw[item], "float32")
                else:
                    for item in T.unroll(vector):
                        bias_values[item] = 0.0

                first_slot = slots[seq] if pooled else seq
                if first >= start + span and first + rows <= end and first_slot >= 0:
                    for row in T.unroll(rows + span):
                        for item in T.vectorized(vector):
                            window[row, item] = x[first - span + row, column + item]
                    for row in T.unroll(rows):
                        emit(
                            window, weights, bias_values, sums, output, first + row, column, row, y
                        )
                else:
                    next_token = first
                    while next_token < tile_end:
                        while next_token >= end:
                            seq += 1
                            end = cuts[seq + 1]
                        sequence_start = cuts[seq]
                        slot = slots[seq] if pooled else seq
                        segment_end = T.min(end, tile_end)
                        if slot >= 0 and slot < pool:
                            for tap in T.unroll(span):
                                source = next_token - span + tap
                                if source >= sequence_start:
                                    for item in T.vectorized(vector):
                                        history[tap, item] = x[source, column + item]
                                else:
                                    for item in T.unroll(vector):
                                        history[tap, item] = T.cast(0, dtype)
                                    if has_init and flags[seq] != 0:
                                        for item in T.unroll(vector):
                                            history[tap, item] = state[
                                                slot, column + item, source + span - sequence_start
                                            ]
                            for token in T.serial(next_token, segment_end):
                                for item in T.vectorized(vector):
                                    history[span, item] = x[token, column + item]
                                emit(
                                    history, weights, bias_values, sums, output, token, column, 0, y
                                )
                                for tap in T.unroll(span):
                                    for item in T.unroll(vector):
                                        history[tap, item] = history[tap + 1, item]
                        else:
                            for token in T.serial(next_token, segment_end):
                                for item in T.vectorized(vector):
                                    y[token, column + item] = T.cast(0, dtype)
                        next_token = segment_end

    return main
