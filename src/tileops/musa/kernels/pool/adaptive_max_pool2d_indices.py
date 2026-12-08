"""Warp-owned global adaptive max pooling with flat indices."""

import functools

import tilelang
import tilelang.language as T

WARP_LANES = 32
MAX_TAPS_PER_LANE = 4


@functools.lru_cache(maxsize=32)
def global_argmax(rows, area, dtype):
    warps = 4
    rows_per_cta = 2 * warps
    taps = max(WARP_LANES, tilelang.next_power_of_2(area))
    values_per_lane = taps // WARP_LANES
    layout = T.Fragment(
        (rows_per_cta, taps),
        forward_thread_fn=lambda row, col: row % warps * WARP_LANES + col % WARP_LANES,
        forward_index_fn=lambda row, col: row // warps * values_per_lane + col // WARP_LANES,
    )

    @tilelang.jit(out_idx=[1, 2], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((rows, area), dtype),
            out: T.Tensor((rows,), dtype),
            indices: T.Tensor((rows,), "int64"),
        ):
            with T.Kernel(T.ceildiv(rows, rows_per_cta), threads=warps * WARP_LANES) as block:
                data = T.alloc_fragment((rows_per_cta, taps), "float32")
                scores = T.alloc_fragment((rows_per_cta, taps), "float32")
                rank = T.alloc_fragment((rows_per_cta, taps), "int32")
                peak = T.alloc_fragment((rows_per_cta,), "float32")
                winner = T.alloc_fragment((rows_per_cta,), "int32")
                T.annotate_layout({data: layout, scores: layout, rank: layout})
                for row, tap in T.Parallel(rows_per_cta, taps):
                    plane = block * rows_per_cta + row
                    data[row, tap] = T.if_then_else(
                        (plane < rows) & (tap < area),
                        T.cast(x[plane, tap], "float32"),
                        -T.infinity("float32"),
                    )
                    scores[row, tap] = T.if_then_else(
                        T.isnan(data[row, tap]), -T.infinity("float32"), data[row, tap]
                    )
                T.reduce_max(scores, peak, dim=1)
                for row, tap in T.Parallel(rows_per_cta, taps):
                    rank[row, tap] = T.if_then_else(
                        T.isnan(data[row, tap]),
                        -1 - tap,
                        T.if_then_else((tap < area) & (scores[row, tap] == peak[row]), tap, area),
                    )
                T.reduce_min(rank, winner, dim=1)
                for row in T.Parallel(rows_per_cta):
                    plane = block * rows_per_cta + row
                    if plane < rows:
                        index = T.if_then_else(winner[row] < 0, -1 - winner[row], winner[row])
                        out[plane] = x[plane, index]
                        indices[plane] = T.cast(index, "int64")

        return main

    return build()


def compile_global_argmax(kernel):
    """Use a register-only reduction for short contiguous full planes."""
    call = kernel.call
    area = call.h_in * call.w_in
    if call.out_h * call.out_w != 1 or area > WARP_LANES * MAX_TAPS_PER_LANE:
        return None
    rows = call.n * call.c_in
    program = global_argmax(rows, area, kernel.dtype_str)

    def run(x):
        return program(x.reshape(rows, area))

    return run
