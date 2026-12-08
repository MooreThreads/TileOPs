import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES


@functools.lru_cache(maxsize=32)
def row_avg_pool3d(window, dtype):
    d_in, h_in, w_in = window.size
    kernel_d, kernel_h, kernel_w = window.kernel
    stride_d, stride_h, stride_w = window.stride
    pad_d, pad_h, pad_w = window.pad
    out_d, out_h, out_w = window.out
    volumes, divisor = window.rows, window.divisor
    threads = 4 * WARP_LANES
    column_lanes = 1 << (out_w - 1).bit_length()
    tile_rows = threads // column_lanes
    rows = volumes * out_d * out_h
    pair_halo = (kernel_w, stride_w, pad_w) == (3, 2, 1) and out_w * stride_w == w_in

    @tilelang.jit(out_idx=[1], compile_flags=["-O3"])
    def kernel():
        @T.prim_func
        def main(
            x: T.Tensor((volumes, d_in, h_in, w_in), dtype),
            out: T.Tensor((volumes, out_d, out_h, out_w), dtype),
        ):
            with T.Kernel(T.ceildiv(rows, tile_rows), threads=threads) as block:
                lane = T.get_thread_binding()
                row = block * tile_rows + lane // column_lanes
                column = lane % column_lanes
                valid = (rows % tile_rows == 0 or row < rows) and (
                    out_w == column_lanes or column < out_w
                )
                volume = row // (out_d * out_h)
                out_front = row // out_h % out_d
                out_top = row % out_h
                front = out_front * stride_d - pad_d
                top = out_top * stride_h - pad_h
                left = column * stride_w - pad_w
                total = T.alloc_var("float32", 0.0)
                if pair_halo:
                    for depth in T.unroll(kernel_d):
                        for height in T.unroll(kernel_h):
                            id_ = front + depth
                            ih = top + height
                            center = T.alloc_var("float32", 0.0)
                            right = T.alloc_var("float32", 0.0)
                            if valid and 0 <= id_ < d_in and 0 <= ih < h_in:
                                center = T.cast(x[volume, id_, ih, left + 1], "float32")
                                right = T.cast(x[volume, id_, ih, left + 2], "float32")
                            peer = T.alloc_var("float32", T.shfl_up(right, 1))
                            total += T.if_then_else(column == 0, T.float32(0), peer)
                            total += center
                            total += right
                elif valid:
                    for depth in T.unroll(kernel_d):
                        for height in T.unroll(kernel_h):
                            for width in T.unroll(kernel_w):
                                id_ = front + depth
                                ih = top + height
                                iw = left + width
                                if 0 <= id_ < d_in and 0 <= ih < h_in and 0 <= iw < w_in:
                                    total += T.cast(x[volume, id_, ih, iw], "float32")
                if valid:
                    out[volume, out_front, out_top, column] = T.cast(
                        total / T.cast(divisor, "float32"), dtype
                    )

        return main

    return kernel()
