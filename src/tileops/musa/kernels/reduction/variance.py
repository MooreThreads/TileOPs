import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES


@tilelang.jit(out_idx=[1], target="musa")
def variance_held_rows_f32(rows, cols, correction):
    return _variance_held_rows_tir(rows, cols, correction, False)


@tilelang.jit(out_idx=[1], target="musa")
def std_held_rows_f32(rows, cols, correction):
    return _variance_held_rows_tir(rows, cols, correction, False, standard_deviation=True)


@tilelang.jit(out_idx=[1, 2], target="musa")
def variance_mean_held_rows_f32(rows, cols, correction):
    return _variance_held_rows_tir(rows, cols, correction, True)


@tilelang.jit(out_idx=[1, 2], target="musa")
def variance_mean_held_edges_f16(planes, rows, cols, threads, correction):
    return _variance_held_edges_f16_tir(planes, rows, cols, threads, correction, True)


def _variance_held_rows_tir(rows, cols, correction, with_mean, standard_deviation=False):
    """Keep centered inputs in registers across the two row reductions."""
    rows_per_cta, lanes, width = 2, 256, 4
    warps = lanes // WARP_LANES
    cross_steps = warps.bit_length() - 1
    stride = width * lanes
    groups, tail = divmod(cols, stride)
    slots = (groups + 1) * width

    @T.macro
    def row_sum(total, scratch, phase, local_row, lane):
        for step in T.unroll(WARP_SHUFFLE_STAGES):
            total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> step)
        if lane % WARP_LANES == 0:
            scratch[phase, local_row, lane // WARP_LANES] = total[0]
        T.sync_threads()
        total[0] = scratch[phase, local_row, lane % warps]
        for step in T.unroll(cross_steps):
            total[0] += T.shfl_xor(total[0], T.int32(1) << step)

    @T.macro
    def reduce_rows(x, out, means):
        with T.Kernel(T.ceildiv(rows, rows_per_cta), threads=rows_per_cta * lanes) as block:
            tid = T.get_thread_binding()
            local_row = tid // lanes
            lane = tid % lanes
            row = block * rows_per_cta + local_row
            values = T.alloc_local((slots,), "float32")
            scratch = T.alloc_shared((2, rows_per_cta, warps), "float32")
            total = T.alloc_local((1,), "float32")
            active = rows % rows_per_cta == 0 or row < rows
            anchor = T.if_then_else(active, x[row, 0], 0.0)
            for group in T.unroll(groups):
                col = group * stride + lane * width
                for item in T.vectorized(width):
                    values[group * width + item] = T.if_then_else(
                        active, x[row, col + item] - anchor, 0.0
                    )
            if tail:
                col = groups * stride + lane * width
                for item in T.vectorized(width):
                    values[groups * width + item] = T.if_then_else(
                        active and col < cols, x[row, col + item] - anchor, 0.0
                    )

            total[0] = 0.0
            for item in T.unroll((groups + (tail != 0)) * width):
                total[0] += values[item]
            row_sum(total, scratch, 0, local_row, lane)
            mean = T.alloc_var("float32", total[0] * (1.0 / cols))
            total[0] = 0.0
            for item in T.unroll(groups * width):
                delta = values[item] - mean
                total[0] += delta * delta
            if tail and lane * width < tail:
                for item in T.unroll(width):
                    delta = values[groups * width + item] - mean
                    total[0] += delta * delta
            row_sum(total, scratch, 1, local_row, lane)
            if lane == 0 and active:
                variance = total[0] * (1.0 / (cols - correction))
                out[row] = T.sqrt(variance) if standard_deviation else variance
                if with_mean:
                    means[row] = mean + anchor

    if with_mean:

        @T.prim_func
        def main(
            x: T.Tensor((rows, cols), "float32"),
            out: T.Tensor((rows,), "float32"),
            means: T.Tensor((rows,), "float32"),
        ):
            reduce_rows(x, out, means)
    else:

        @T.prim_func
        def main(x: T.Tensor((rows, cols), "float32"), out: T.Tensor((rows,), "float32")):
            reduce_rows(x, out, out)

    return main


@tilelang.jit(out_idx=[1], target="musa")
def variance_held_edges_f16(outer, rows, cols, threads, correction):
    return _variance_held_edges_f16_tir(outer, rows, cols, threads, correction, False)


def _variance_held_edges_f16_tir(outer, rows, cols, threads, correction, with_mean):
    """Fuse the non-contiguous edge reduction into one direct-stride kernel."""
    items = 8
    count = outer * cols
    warps = threads // WARP_LANES

    @T.macro
    def reduce_block(total, scratch, phase, thread):
        for step in T.unroll(WARP_SHUFFLE_STAGES):
            total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> step)
        if thread % WARP_LANES == 0:
            scratch[phase, thread // WARP_LANES] = total[0]
        T.sync_threads()
        total[0] = scratch[phase, thread % warps]
        for step in T.unroll(warps.bit_length() - 1):
            total[0] += T.shfl_xor(total[0], T.int32(1) << step)

    @T.macro
    def reduce_edges(x, out, mean):
        with T.Kernel(rows, threads=threads) as block:
            thread = T.get_thread_binding()
            values = T.alloc_local((outer * items,), "float16")
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((2, warps), "float32")
            anchor = T.float32(0) if with_mean else T.cast(x[0, block, 0], "float32")

            total[0] = 0.0
            if cols == threads * items or thread * items < cols:
                for plane in T.unroll(outer):
                    for item in T.vectorized(items):
                        values[plane * items + item] = x[plane, block, thread * items + item]
                for item in T.unroll(outer * items):
                    total[0] += T.cast(values[item], "float32") - anchor
            reduce_block(total, scratch, 0, thread)
            center = T.alloc_var("float32", total[0] * (1.0 / count))
            total[0] = 0.0
            if cols == threads * items or thread * items < cols:
                for item in T.unroll(outer * items):
                    delta = (T.cast(values[item], "float32") - anchor) - center
                    total[0] += delta * delta
            reduce_block(total, scratch, 1, thread)
            if thread == 0:
                out[block] = T.cast(total[0] * (1.0 / (count - correction)), "float16")
                if with_mean:
                    mean[block] = T.cast(center, "float16")

    if with_mean:

        @T.prim_func
        def main(
            x: T.Tensor((outer, rows, cols), "float16"),
            out: T.Tensor((rows,), "float16"),
            mean: T.Tensor((rows,), "float16"),
        ):
            reduce_edges(x, out, mean)
    else:

        @T.prim_func
        def main(x: T.Tensor((outer, rows, cols), "float16"), out: T.Tensor((rows,), "float16")):
            reduce_edges(x, out, out)

    return main
