import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.reduction._primitives import exp_shifted


@tilelang.jit(out_idx=[1], target="musa")
def logsumexp_held_rows(rows: int, cols: int, dtype: str):
    """Keep input rows in registers and share only warp partials."""
    block_rows, warps = (8, 2) if dtype == "float16" else (4, 4)
    row_threads, vec = warps * WARP_LANES, 8
    cross_steps = warps.bit_length() - 1
    tile = row_threads * vec
    groups = (cols + tile - 1) // tile
    slots = groups * vec

    @T.prim_func
    def main(x: T.Tensor[(rows, cols), dtype], y: T.Tensor[(rows,), dtype]):
        with T.Kernel(T.ceildiv(rows, block_rows), threads=block_rows * row_threads) as block:
            thread = T.get_thread_binding()
            local_row = thread // row_threads
            lane = thread % row_threads
            row = block * block_rows + local_row
            values = T.alloc_local((slots,), dtype)
            peak = T.alloc_local((1,), "float32")
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((2, block_rows, warps), "float32")

            for group in T.unroll(groups):
                col = (group * row_threads + lane) * vec
                if (rows % block_rows == 0 or row < rows) and (cols % tile == 0 or col < cols):
                    for component in T.vectorized(vec):
                        values[group * vec + component] = x[row, col + component]
                else:
                    for component in T.unroll(vec):
                        values[group * vec + component] = -T.infinity(dtype)
            peak[0] = T.cast(values[0], "float32")
            for slot in T.unroll(1, slots):
                peak[0] = T.max(peak[0], T.cast(values[slot], "float32"))
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(WARP_LANES // 2) >> hop))
            if lane % WARP_LANES == 0:
                scratch[0, local_row, lane // WARP_LANES] = peak[0]
            T.sync_threads()
            peak[0] = scratch[0, local_row, lane % warps]
            for hop in T.unroll(cross_steps):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(1) << hop))
            shift = T.if_then_else(T.abs(peak[0]) == T.infinity("float32"), 0.0, peak[0])

            total[0] = 0.0
            for slot in T.unroll(slots):
                total[0] += exp_shifted(T.cast(values[slot], "float32"), shift)
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> hop)
            if lane % WARP_LANES == 0:
                scratch[1, local_row, lane // WARP_LANES] = total[0]
            T.sync_threads()
            total[0] = scratch[1, local_row, lane % warps]
            for hop in T.unroll(cross_steps):
                total[0] += T.shfl_xor(total[0], T.int32(1) << hop)
            if lane == 0 and (rows % block_rows == 0 or row < rows):
                y[row] = T.cast(shift + T.log(total[0]), dtype)

    return main


@tilelang.jit(out_idx=[1], target="musa")
def logsumexp_held_edges(outer, rows, cols, threads):
    """Reduce the contiguous runs of a kept row without a global partials buffer."""
    vec = 8
    warps = threads // WARP_LANES
    cross_steps = warps.bit_length() - 1

    @T.prim_func
    def main(x: T.Tensor((outer, rows, cols), "float16"), y: T.Tensor((rows,), "float16")):
        with T.Kernel(rows, threads=threads) as row:
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            values = T.alloc_local((outer * vec,), "float16")
            peak = T.alloc_local((1,), "float32")
            sums = T.alloc_local((vec,), "float32")
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((2, warps), "float32")

            peak[0] = -T.infinity("float32")
            if cols == threads * vec or thread * vec < cols:
                for plane in T.unroll(outer):
                    for component in T.vectorized(vec):
                        values[plane * vec + component] = x[plane, row, thread * vec + component]
                    for component in T.unroll(vec):
                        peak[0] = T.max(peak[0], T.cast(values[plane * vec + component], "float32"))
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(WARP_LANES // 2) >> hop))
            if lane == 0:
                scratch[0, thread // WARP_LANES] = peak[0]
            T.sync_threads()
            peak[0] = scratch[0, lane % warps]
            for hop in T.unroll(cross_steps):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(1) << hop))
            shift = T.if_then_else(T.abs(peak[0]) == T.infinity("float32"), 0.0, peak[0])

            for component in T.unroll(vec):
                sums[component] = 0.0
            if cols == threads * vec or thread * vec < cols:
                for plane in T.unroll(outer):
                    for component in T.unroll(vec):
                        sums[component] += exp_shifted(
                            T.cast(values[plane * vec + component], "float32"), shift
                        )
            total[0] = 0.0
            for component in T.unroll(vec):
                total[0] += sums[component]
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> hop)
            if lane == 0:
                scratch[1, thread // WARP_LANES] = total[0]
            T.sync_threads()
            if thread == 0:
                total[0] = 0.0
                for warp in T.unroll(warps):
                    total[0] += scratch[1, warp]
                y[row] = T.cast(shift + T.log(total[0]), "float16")

    return main
