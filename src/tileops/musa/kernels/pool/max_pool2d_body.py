"""MUSA body for the tile-based MaxPool2d kernel.

The portable body (:mod:`tileops._kernels.pool.max_pool2d`) walks the band and the two
window passes with ``T.serial`` loops. On MUSA that lowering keeps the band and row
maxima in a dynamically indexed local array, which lands in local memory: measured on
``alexnet-ceil`` fp16 the same tile ran 0.198 ms against 0.049 ms once the loops are
unrolled, and the fp32/bfloat16 siblings of a shape could differ by 2.6x with byte
identical C but different register allocation. ``T.unroll`` makes every index into those
arrays a constant, so the arrays stay in registers and the three dtypes agree.

The tiling rule lives in :class:`tileops.musa.kernels.pool.MaxPool2dKernel`.
"""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.pool.call_spec import MaxPoolCall
from tileops._kernels.pool.common import pool_output_dim

__all__ = ["musa_max_pool2d_kernel", "musa_max_pool2d_stem", "musa_max_pool2d_window_pairs"]


@functools.lru_cache(maxsize=32)
def musa_max_pool2d_kernel(call: MaxPoolCall, dtype: str):
    (h_in, w_in), (kernel_h, kernel_w), (stride_h, stride_w) = call.size, call.window, call.stride
    (pad_h, pad_w), (dilation_h, dilation_w) = call.pad, call.dilation
    accum_dtype = "float"
    out_h = pool_output_dim(h_in, kernel_h, stride_h, pad_h, call.ceil_mode, dilation_h)
    out_w = pool_output_dim(w_in, kernel_w, stride_w, pad_w, call.ceil_mode, dilation_w)
    rows = call.n * call.c_in
    rows_inside = pad_h == 0 and (out_h - 1) * stride_h + (kernel_h - 1) * dilation_h < h_in
    cols_inside = pad_w == 0 and (out_w - 1) * stride_w + (kernel_w - 1) * dilation_w < w_in

    @tilelang.jit(out_idx=[1], compile_flags=["-O3", "-DENABLE_BF16"])
    def _max_pool2d_func(
        block_m: int, threads: int, tile_h: int, tile_w: int, aligned: bool = True
    ):
        # Input extent one thread's outputs span on each axis.
        band_h = (tile_h - 1) * stride_h + (kernel_h - 1) * dilation_h + 1
        band_w = (tile_w - 1) * stride_w + (kernel_w - 1) * dilation_w + 1
        tiles_h = -(-out_h // tile_h)
        tiles_w = -(-out_w // tile_w)
        total = rows * tiles_h * tiles_w
        tile_full = total % block_m == 0
        tile_exact = out_h % tile_h == 0 and out_w % tile_w == 0
        window_inside = rows_inside and cols_inside
        # Every tile starts the same distance into its row, so one check settles
        # 16-byte alignment for all of them.
        vector_width = VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize
        vector_band = (
            aligned
            and window_inside
            and band_w % vector_width == 0
            and (tile_w * stride_w) % vector_width == 0
        )

        def safe_h(ih):
            return ih if rows_inside else T.max(0, T.min(ih, h_in - 1))

        def safe_w(iw):
            return iw if cols_inside else T.max(0, T.min(iw, w_in - 1))

        @T.prim_func
        def _max_pool2d_main(
            x: T.Tensor((rows, h_in, w_in), dtype),  # type: ignore
            out: T.Tensor((rows, out_h, out_w), dtype),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(total, block_m), threads=threads) as tile:
                for i in T.Parallel(block_m):
                    idx = tile * block_m + i
                    if tile_full or idx < total:
                        plane_tile = idx // tiles_w
                        tw = idx - plane_tile * tiles_w
                        row = plane_tile // tiles_h
                        th = plane_tile - row * tiles_h
                        top = th * tile_h * stride_h - pad_h
                        left = tw * tile_w * stride_w - pad_w
                        band = T.alloc_local((band_w,), dtype)
                        across = T.alloc_local((band_h * tile_w,), accum_dtype)
                        # Unrolled, so every index below is a constant and both arrays
                        # are registers rather than local memory.
                        for r in T.unroll(band_h):
                            ih = top + r
                            if vector_band:
                                for run in T.unroll(band_w // vector_width):
                                    for t in T.vectorized(vector_width):
                                        band[run * vector_width + t] = x[
                                            row, ih, left + run * vector_width + t
                                        ]
                            else:
                                for t in T.unroll(band_w):
                                    iw = left + t
                                    if window_inside:
                                        band[t] = x[row, ih, iw]
                                    else:
                                        # A position outside the input is read
                                        # from a clamped address and replaced, so
                                        # every thread walks the same band.
                                        band[t] = T.if_then_else(
                                            (rows_inside or ((ih >= 0) and (ih < h_in)))
                                            and (cols_inside or ((iw >= 0) and (iw < w_in))),
                                            x[row, safe_h(ih), safe_w(iw)],
                                            -T.infinity(dtype),
                                        )
                            # Row maxima: the column pass below reads each one
                            # kernel_h times, so the band is read once.
                            for j in T.unroll(tile_w):
                                run = T.alloc_var(T.float32)
                                run = T.cast(band[j * stride_w], accum_dtype)
                                for kw in T.unroll(kernel_w - 1):
                                    v = T.cast(
                                        band[j * stride_w + (kw + 1) * dilation_w],
                                        accum_dtype,
                                    )
                                    # NaN enters `run` and never leaves, since a
                                    # later value fails `v > NaN`.
                                    run = T.if_then_else(T.isnan(v) or (v > run), v, run)
                                across[r * tile_w + j] = run
                        for a in T.unroll(tile_h):
                            for j in T.unroll(tile_w):
                                run = T.alloc_var(T.float32)
                                run = across[(a * stride_h) * tile_w + j]
                                for kh in T.unroll(kernel_h - 1):
                                    v = across[(a * stride_h + (kh + 1) * dilation_h) * tile_w + j]
                                    run = T.if_then_else(T.isnan(v) or (v > run), v, run)
                                oh_ = th * tile_h + a
                                ow_ = tw * tile_w + j
                                if tile_exact or ((oh_ < out_h) and (ow_ < out_w)):
                                    out[row, oh_, ow_] = T.cast(run, dtype)

        return _max_pool2d_main

    return _max_pool2d_func


@tilelang.jit(out_idx=[1], compile_flags=["-O3", "-DENABLE_BF16"])
def musa_max_pool2d_stem(planes: int, height: int, width: int, dtype: str):
    """Four output rows per block; each active lane folds two adjacent outputs."""
    warps = 4
    out_h, out_w = T.ceildiv(height, 2), T.ceildiv(width, 2)
    strips = T.ceildiv(out_h, warps)

    @T.prim_func
    def main(
        source: T.Tensor((planes, height, width), dtype),
        output: T.Tensor((planes, out_h, out_w), dtype),
    ):
        with T.Kernel(planes * strips, threads=32 * warps) as block:
            thread = T.get_thread_binding()
            plane = block // strips
            row = block % strips * warps + thread // 32
            lane = thread % 32
            col = lane * 4
            if (out_h % warps == 0 or row < out_h) and lane * 2 < out_w:
                segment = T.alloc_local((4,), dtype)
                best = T.alloc_local((2,), T.float32)
                for slot in T.unroll(2):
                    best[slot] = -T.infinity(T.float32)
                for tap in T.unroll(3):
                    ih = row * 2 + tap - 1
                    if (tap != 0 or row > 0) and (height % 2 == 0 or ih < height):
                        if width % 4 == 0:
                            for item in T.vectorized(4):
                                segment[item] = source[plane, ih, col + item]
                        else:
                            for item in T.unroll(4):
                                segment[item] = T.if_then_else(
                                    col + item < width,
                                    source[plane, ih, col + item],
                                    -T.infinity(dtype),
                                )
                        left = T.if_then_else(
                            lane != 0,
                            T.cast(source[plane, ih, col - 1], T.float32),
                            -T.infinity(T.float32),
                        )
                        even = T.alloc_var(T.float32, init=left)
                        odd = T.alloc_var(T.float32, init=T.cast(segment[1], T.float32))
                        for item in T.unroll(2):
                            first = T.cast(segment[item], T.float32)
                            second = T.cast(segment[item + 2], T.float32)
                            even = T.if_then_else(T.isnan(first) or first > even, first, even)
                            odd = T.if_then_else(T.isnan(second) or second > odd, second, odd)
                        best[0] = T.if_then_else(T.isnan(even) or even > best[0], even, best[0])
                        best[1] = T.if_then_else(T.isnan(odd) or odd > best[1], odd, best[1])
                if out_w % 2 == 0:
                    for slot in T.vectorized(2):
                        output[plane, row, lane * 2 + slot] = T.cast(best[slot], dtype)
                else:
                    for slot in T.unroll(2):
                        if lane * 2 + slot < out_w:
                            output[plane, row, lane * 2 + slot] = T.cast(best[slot], dtype)

    return main


@tilelang.jit(out_idx=[1], compile_flags=["-O3", "-DENABLE_BF16"])
def musa_max_pool2d_window_pairs(planes: int, height: int, width: int, dtype: str):
    """Vectorize complete rows when they fill the CTA's lane budget."""
    itemsize = getattr(torch, dtype).itemsize
    wide_dtype = itemsize == 4
    lane_budget = (2 if wide_dtype else 8) * WARP_LANES
    out_h, out_w = height // 2, width // 2
    full_vector = VECTOR_ACCESS_BYTES // (2 * itemsize)
    outputs_per_lane = full_vector if out_w % full_vector == 0 else 2
    groups_per_row = out_w // outputs_per_lane
    rows = planes * out_h
    rows_per_block = lane_budget // groups_per_row
    if not wide_dtype and rows_per_block:
        rows_per_block = 1 << (rows_per_block.bit_length() - 1)
    groups_per_block = rows_per_block * groups_per_row
    whole_rows = groups_per_block * 8 >= lane_budget * 7
    if not whole_rows:
        outputs_per_lane = 2
        groups_per_row = out_w // outputs_per_lane
    groups = rows * groups_per_row
    taps_per_lane = 2 * outputs_per_lane
    threads = lane_budget
    if whole_rows and not wide_dtype:
        threads = (groups_per_block + WARP_LANES - 1) // WARP_LANES * WARP_LANES
    blocks = T.ceildiv(rows, rows_per_block) if whole_rows else T.ceildiv(groups, threads)
    full_blocks = rows % rows_per_block == 0 if whole_rows else groups % threads == 0

    @T.prim_func
    def main(
        x: T.Tensor((planes, height, width), dtype),
        y: T.Tensor((planes, out_h, out_w), dtype),
    ):
        source = T.Tensor((planes * height * width,), dtype, x.data)
        output = T.Tensor((planes * out_h * out_w,), dtype, y.data)
        with T.Kernel(blocks, threads=threads) as block:
            lane = T.get_thread_binding()
            if whole_rows:
                row = block * rows_per_block + lane // groups_per_row
                col = lane % groups_per_row * taps_per_lane
                group = row * groups_per_row + lane % groups_per_row
                first = row * (2 * width) + col
            else:
                group = block * threads + lane
                first = group // groups_per_row * width + group * taps_per_lane
            if (not whole_rows or threads == groups_per_block or lane < groups_per_block) and (
                full_blocks or group < groups
            ):
                top = T.alloc_local((taps_per_lane,), dtype)
                bottom = T.alloc_local((taps_per_lane,), dtype)
                result = T.alloc_local((outputs_per_lane,), dtype)
                for tap in T.vectorized(taps_per_lane):
                    top[tap] = source[first + tap]
                    bottom[tap] = source[first + width + tap]
                for slot in T.unroll(outputs_per_lane):
                    peak = T.alloc_var(T.float32, init=T.cast(top[slot * 2], T.float32))
                    upper_right = T.cast(top[slot * 2 + 1], T.float32)
                    lower_left = T.cast(bottom[slot * 2], T.float32)
                    lower_right = T.cast(bottom[slot * 2 + 1], T.float32)
                    peak = T.if_then_else(
                        T.isnan(upper_right) or upper_right > peak, upper_right, peak
                    )
                    peak = T.if_then_else(
                        T.isnan(lower_left) or lower_left > peak, lower_left, peak
                    )
                    peak = T.if_then_else(
                        T.isnan(lower_right) or lower_right > peak, lower_right, peak
                    )
                    result[slot] = T.cast(peak, dtype)
                for slot in T.vectorized(outputs_per_lane):
                    output[group * outputs_per_lane + slot] = result[slot]

    return main
