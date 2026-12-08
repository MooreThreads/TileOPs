import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.reduction._primitives import exp_shifted, keeps_input_rows
from tileops._kernels.reduction.softmax import _SoftmaxKernelBase
from tileops._kernels.reduction.softmax_warp_rows import _softmax_warp_rows_kernel


def init_softmax_warp_rows(self, call):
    """Use one warp per CTA without a MUSA resident-thread count."""
    _SoftmaxKernelBase.__init__(self, call)
    lanes, per_lane = self._plan(call)
    self.kernel = _softmax_warp_rows_kernel(
        call.m,
        call.n,
        call.op_kind,
        self.dtype_str,
        self.dtype_to_str(call.out_dtype),
        lanes=lanes,
        per_lane=per_lane,
        warps=1,
        keep=keeps_input_rows(call),
    )
    self.init_config(None)


def softmax_fused_split_threads(cls, call):
    """Use the two-pass split because MUSA cannot lower a grid barrier."""
    return None


@tilelang.jit(out_idx=[1])
def softmax_row_f32(rows: int, cols: int):
    """Normalize a wide FP32 row in one CTA with a reverse writeback pass."""
    threads, tile, vec = 1024, 8192, 4
    groups = tile // (threads * vec)
    elements = groups * vec
    warps = threads // WARP_LANES
    tiles = cols // tile
    neg_inf = float("-inf")

    @T.prim_func
    def main(x: T.Tensor((rows, cols), "float32"), y: T.Tensor((rows, cols), "float32")):
        with T.Kernel(rows, threads=threads) as row:
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            values = T.alloc_local((elements,), "float32")
            maxima = T.alloc_local((elements,), "float32")
            sums = T.alloc_local((elements,), "float32")
            peak = T.alloc_local((1,), "float32")
            total = T.alloc_local((1,), "float32")
            warp_stats = T.alloc_shared((2, warps), "float32")

            for slot in T.unroll(elements):
                maxima[slot] = neg_inf
                sums[slot] = 0.0
            for step in T.serial(tiles):
                for group in T.unroll(groups):
                    col = step * tile + (group * threads + thread) * vec
                    for component in T.vectorized(vec):
                        values[group * vec + component] = x[row, col + component]
                for slot in T.unroll(elements):
                    top = T.max(maxima[slot], values[slot])
                    sums[slot] = T.if_then_else(
                        top == neg_inf,
                        sums[slot],
                        sums[slot] * exp_shifted(maxima[slot], top)
                        + exp_shifted(values[slot], top),
                    )
                    maxima[slot] = top

            peak[0] = maxima[0]
            for slot in T.unroll(1, elements):
                peak[0] = T.max(peak[0], maxima[slot])
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(WARP_LANES // 2) >> hop))
            if lane == 0:
                warp_stats[0, thread // WARP_LANES] = peak[0]
            T.sync_threads()
            peak[0] = warp_stats[0, lane]
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(WARP_LANES // 2) >> hop))

            total[0] = 0.0
            for slot in T.unroll(elements):
                total[0] += sums[slot] * exp_shifted(maxima[slot], peak[0])
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> hop)
            if lane == 0:
                warp_stats[1, thread // WARP_LANES] = total[0]
            T.sync_threads()
            total[0] = warp_stats[1, lane]
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> hop)
            scale = 1.0 / total[0]

            for back in T.serial(tiles):
                for group in T.unroll(groups):
                    col = (tiles - 1 - back) * tile + (group * threads + thread) * vec
                    for component in T.vectorized(vec):
                        values[group * vec + component] = x[row, col + component]
                    for component in T.unroll(vec):
                        slot = group * vec + component
                        values[slot] = exp_shifted(values[slot], peak[0]) * scale
                    for component in T.vectorized(vec):
                        y[row, col + component] = values[group * vec + component]

    return main


@tilelang.jit(out_idx=[1], target="musa")
def softmax_wide_16bit(rows, cols, dtype, log_softmax, threads, held_groups):
    """One CTA per row, retaining its first vectors across the reductions."""
    vec = 8
    tile = threads * vec
    groups = cols // tile
    online_log = log_softmax and held_groups < groups
    warps = threads // WARP_LANES
    cross_steps = warps.bit_length() - 1

    @T.macro
    def update_log_stats(values, offset, peak, total):
        next_peak = T.alloc_local((1,), "float32")
        next_peak[0] = peak[0]
        for component in T.unroll(vec):
            next_peak[0] = T.max(next_peak[0], T.cast(values[offset + component], "float32"))
        total[0] *= exp_shifted(peak[0], next_peak[0])
        for component in T.unroll(vec):
            total[0] += exp_shifted(T.cast(values[offset + component], "float32"), next_peak[0])
        peak[0] = next_peak[0]

    @T.prim_func
    def main(x: T.Tensor[(rows, cols), dtype], y: T.Tensor[(rows, cols), dtype]):
        with T.Kernel(rows, threads=threads) as row:
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            held = T.alloc_local((held_groups * vec,), dtype)
            values = T.alloc_local((vec,), dtype)
            result = T.alloc_local((vec,), dtype)
            peak = T.alloc_local((1,), "float32")
            lane_peak = T.alloc_local((1,), "float32")
            sums = T.alloc_local((vec,), "float32")
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((2, warps), "float32")

            if online_log:
                lane_peak[0] = -T.float32(3.4028234663852886e38)
                total[0] = 0.0
            else:
                peak[0] = -T.infinity("float32")
            for group in T.unroll(held_groups):
                for component in T.vectorized(vec):
                    held[group * vec + component] = x[row, group * tile + thread * vec + component]
                if online_log:
                    update_log_stats(held, group * vec, lane_peak, total)
                else:
                    for component in T.unroll(vec):
                        peak[0] = T.max(peak[0], T.cast(held[group * vec + component], "float32"))
            for group in T.serial(held_groups, groups):
                for component in T.vectorized(vec):
                    values[component] = x[row, group * tile + thread * vec + component]
                if online_log:
                    update_log_stats(values, 0, lane_peak, total)
                else:
                    for component in T.unroll(vec):
                        peak[0] = T.max(peak[0], T.cast(values[component], "float32"))
            if online_log:
                peak[0] = lane_peak[0]
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(WARP_LANES // 2) >> hop))
            if lane == 0:
                scratch[0, thread // WARP_LANES] = peak[0]
            T.sync_threads()
            peak[0] = scratch[0, lane % warps]
            for hop in T.unroll(cross_steps):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(1) << hop))

            if online_log:
                total[0] *= exp_shifted(lane_peak[0], peak[0])
            else:
                for component in T.unroll(vec):
                    sums[component] = 0.0
                for group in T.unroll(held_groups):
                    for component in T.unroll(vec):
                        sums[component] += exp_shifted(
                            T.cast(held[group * vec + component], "float32"), peak[0]
                        )
                for back in T.serial(groups - held_groups):
                    group = groups - back - 1
                    for component in T.vectorized(vec):
                        values[component] = x[row, group * tile + thread * vec + component]
                    for component in T.unroll(vec):
                        sums[component] += exp_shifted(
                            T.cast(values[component], "float32"), peak[0]
                        )
                total[0] = 0.0
                for component in T.unroll(vec):
                    total[0] += sums[component]
            for hop in T.unroll(WARP_SHUFFLE_STAGES):
                total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> hop)
            if lane == 0:
                scratch[1, thread // WARP_LANES] = total[0]
            T.sync_threads()
            total[0] = scratch[1, lane % warps]
            for hop in T.unroll(cross_steps):
                total[0] += T.shfl_xor(total[0], T.int32(1) << hop)
            scale = T.log(total[0]) if log_softmax else 1.0 / total[0]

            for group in T.serial(groups - 1, held_groups - 1, -1):
                for component in T.vectorized(vec):
                    values[component] = x[row, group * tile + thread * vec + component]
                for component in T.unroll(vec):
                    value = T.cast(values[component], "float32")
                    normalized = (
                        value - peak[0] - scale
                        if log_softmax
                        else exp_shifted(value, peak[0]) * scale
                    )
                    result[component] = T.cast(normalized, dtype)
                for component in T.vectorized(vec):
                    y[row, group * tile + thread * vec + component] = result[component]
            for group in T.unroll(held_groups):
                for component in T.unroll(vec):
                    value = T.cast(held[group * vec + component], "float32")
                    normalized = (
                        value - peak[0] - scale
                        if log_softmax
                        else exp_shifted(value, peak[0]) * scale
                    )
                    result[component] = T.cast(normalized, dtype)
                for component in T.vectorized(vec):
                    y[row, group * tile + thread * vec + component] = result[component]

    return main
