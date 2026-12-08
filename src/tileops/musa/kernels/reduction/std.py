import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES

STD_VECTOR_ITEMS = 8


@tilelang.jit(out_idx=[1], target="musa")
def std_held_16bit(planes, rows, cols, threads, correction, dtype, edge):
    """Retain native 16-bit input across both FP32 reductions and fuse the square root."""
    width = STD_VECTOR_ITEMS
    warps = threads // WARP_LANES
    count = planes * cols
    panels = T.ceildiv(cols, threads * width)
    slots = planes * panels * width

    @T.macro
    def reduce_block(total, scratch, phase, lane):
        for step in T.unroll(WARP_SHUFFLE_STAGES):
            total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> step)
        if lane % WARP_LANES == 0:
            scratch[phase, lane // WARP_LANES] = total[0]
        T.sync_threads()
        total[0] = scratch[phase, lane % warps]
        for step in T.unroll(warps.bit_length() - 1):
            total[0] += T.shfl_xor(total[0], T.int32(1) << step)

    @T.macro
    def std(x, out):
        with T.Kernel(rows, threads=threads) as row:
            lane = T.get_thread_binding()
            values = T.alloc_local((slots,), dtype)
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((2, warps), "float32")
            anchor = T.alloc_var("float32", T.cast(x[0, row, 0] if edge else x[row, 0], "float32"))
            total[0] = 0.0
            for plane in T.unroll(planes):
                for panel in T.unroll(panels):
                    col = (panel * threads + lane) * width
                    offset = (plane * panels + panel) * width
                    if cols % (threads * width) == 0 or col < cols:
                        for item in T.vectorized(width):
                            values[offset + item] = (
                                x[plane, row, col + item] if edge else x[row, col + item]
                            )
                        for item in T.unroll(width):
                            total[0] += T.cast(values[offset + item], "float32") - anchor
            reduce_block(total, scratch, 0, lane)
            center = T.alloc_var("float32", total[0] * (1.0 / count))
            total[0] = 0.0
            for plane in T.unroll(planes):
                for panel in T.unroll(panels):
                    col = (panel * threads + lane) * width
                    offset = (plane * panels + panel) * width
                    if cols % (threads * width) == 0 or col < cols:
                        for item in T.unroll(width):
                            delta = (T.cast(values[offset + item], "float32") - anchor) - center
                            total[0] += delta * delta
            reduce_block(total, scratch, 1, lane)
            if lane == 0:
                out[row] = T.cast(T.sqrt(total[0] * (1.0 / (count - correction))), dtype)

    if edge:

        @T.prim_func
        def main(x: T.Tensor((planes, rows, cols), dtype), out: T.Tensor((rows,), dtype)):
            std(x, out)
    else:

        @T.prim_func
        def main(x: T.Tensor((rows, cols), dtype), out: T.Tensor((rows,), dtype)):
            std(x, out)

    return main
