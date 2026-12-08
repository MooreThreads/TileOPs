"""NDHWC implicit-GEMM Conv3d with a contiguous NCDHW epilogue."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.kernel_base import CompiledProgram


@functools.lru_cache(maxsize=64)
def conv3d_pack(n, c_in, d, h, w, c_out, dtype):
    volume = d * h * w
    spatial_tile = 128
    channel_tile = 32
    image_tiles = n * (volume // spatial_tile) * (c_in // channel_tile)

    @tilelang.jit(out_idx=[2, 3], compile_flags=["-O3", "-DENABLE_BF16"])
    def pack():
        @T.prim_func
        def run(
            x: T.Tensor((n, c_in, d, h, w), dtype),
            weight: T.Tensor((c_out, c_in, 3, 3, 3), dtype),
            image: T.Tensor((n, d, h, w, c_in), dtype),
            filters: T.Tensor((c_out, 27 * c_in), dtype),
        ):
            x_flat = T.Tensor((n, c_in, volume), dtype, x.data)
            image_flat = T.Tensor((n, volume, c_in), dtype, image.data)
            weight_flat = T.Tensor((c_out, c_in, 27), dtype, weight.data)
            with T.Kernel(image_tiles + c_out * (c_in // channel_tile), threads=128) as tile:
                transpose = T.alloc_shared((channel_tile, spatial_tile + 8), dtype)
                if tile < image_tiles:
                    batch = tile // ((volume // spatial_tile) * (c_in // channel_tile))
                    channel = (
                        tile // (volume // spatial_tile) % (c_in // channel_tile) * channel_tile
                    )
                    spatial = tile % (volume // spatial_tile) * spatial_tile
                    T.copy(
                        x_flat[batch, channel, spatial],
                        transpose[:, :spatial_tile],
                        disable_tma=True,
                    )
                    for pos, chan in T.Parallel(spatial_tile, channel_tile):
                        image_flat[batch, spatial + pos, channel + chan] = transpose[chan, pos]
                else:
                    oc = (tile - image_tiles) // (c_in // channel_tile)
                    filter_channel = (tile - image_tiles) % (c_in // channel_tile) * channel_tile
                    for tap, chan in T.Parallel(27, channel_tile):
                        filters[oc, tap * c_in + filter_channel + chan] = weight_flat[
                            oc, filter_channel + chan, tap
                        ]

        return run

    return CompiledProgram(pack())


@functools.lru_cache(maxsize=64)
def conv3d_tme(
    n,
    c_in,
    d,
    h,
    w,
    c_out,
    stride,
    dilation,
    padding,
    has_bias,
    dtype,
    block_m,
    block_n,
    block_k,
    stages,
    threads,
    trim_depth,
):
    out_d = (d + 2 * padding - dilation * 2 - 1) // stride + 1
    out_h = (h + 2 * padding - dilation * 2 - 1) // stride + 1
    out_w = (w + 2 * padding - dilation * 2 - 1) // stride + 1
    volume = out_d * out_h * out_w
    producer = threads // 128
    consumers = tuple(range(producer))

    @tilelang.jit(
        out_idx=[2],
        target="musa",
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={"tl.disable_thread_storage_sync": True},
    )
    def kernel():
        @T.macro
        def load(image, filters, lhs, rhs, ready, stage, spatial, batch, channel, step):
            tap = step // (c_in // block_k)
            T.c2d_im2col_3d(
                image,
                lhs,
                step % (c_in // block_k) * block_k,
                spatial % out_w,
                spatial // out_w % out_h,
                spatial // (out_h * out_w),
                batch,
                block_k,
                block_m,
                tap // 9,
                tap // 3 % 3,
                tap % 3,
                out_w,
                out_h,
                out_d,
                stride,
                stride,
                stride,
                dilation,
                dilation,
                dilation,
                padding,
                padding,
                padding,
                barrier=ready[stage],
            )
            T.tma_copy(
                filters[channel : channel + block_n, step * block_k : (step + 1) * block_k],
                rhs,
                barrier=ready[stage],
            )
            T.barrier_arrive(ready[stage])

        @T.macro
        def body(image, filters, output, bias):
            result = T.Tensor((n, c_out, volume), dtype, output.data)
            with T.Kernel(
                T.ceildiv(volume, block_m), c_out // block_n, n, threads=threads + 128
            ) as (
                bx,
                by,
                batch,
            ):
                lhs = T.alloc_shared((stages, block_m, block_k), dtype)
                rhs = T.alloc_shared((stages, block_n, block_k), dtype)
                accum = T.alloc_fragment((block_m, block_n), "float32")
                epilogue = T.alloc_shared((block_n, block_m), dtype)
                ready = T.alloc_barrier([128] * stages)
                free = T.alloc_barrier([threads] * stages)
                stored = T.alloc_barrier(threads)
                spatial = bx * block_m
                channel = by * block_n
                if trim_depth:
                    depth = spatial // (out_h * out_w)
                    first_tap = T.max(0, 1 - depth // dilation)
                    end_tap = T.min(3, 2 + (d - 1 - depth) // dilation)
                    first_step = first_tap * (9 * c_in // block_k)
                    steps = (end_tap - first_tap) * (9 * c_in // block_k)
                else:
                    first_step = 0
                    steps = 27 * (c_in // block_k)
                with T.ws(producer):
                    for step in T.serial(steps):
                        slot = step % stages
                        phase = (step // stages) % 2
                        T.barrier_wait(free[slot], phase ^ 1)
                        load(
                            image,
                            filters,
                            lhs[slot, :, :],
                            rhs[slot, :, :],
                            ready,
                            slot,
                            spatial,
                            batch,
                            channel,
                            step + first_step,
                        )
                with T.ws(*consumers):
                    T.clear(accum)
                    for step in T.serial(steps):
                        slot = step % stages
                        T.barrier_wait(ready[slot], (step // stages) % 2)
                        T.gemm(lhs[slot, :, :], rhs[slot, :, :], accum, transpose_B=True)
                        T.barrier_arrive(free[slot])
                    for pos, chan in T.Parallel(block_m, block_n):
                        if has_bias:
                            epilogue[chan, pos] = T.cast(
                                accum[pos, chan] + T.cast(bias[channel + chan], "float32"), dtype
                            )
                        else:
                            epilogue[chan, pos] = T.cast(accum[pos, chan], dtype)
                    T.barrier_arrive(stored[0])
                    T.barrier_wait(stored[0], 0)
                    T.copy(epilogue, result[batch, channel, spatial], disable_tma=True)

        if has_bias:

            @T.prim_func
            def with_bias(
                image: T.Tensor((n, d, h, w, c_in), dtype),
                filters: T.Tensor((c_out, 27 * c_in), dtype),
                output: T.Tensor((n, c_out, out_d, out_h, out_w), dtype),
                bias: T.Tensor((c_out,), dtype),
            ):
                body(image, filters, output, bias)

            return with_bias

        @T.prim_func
        def without_bias(
            image: T.Tensor((n, d, h, w, c_in), dtype),
            filters: T.Tensor((c_out, 27 * c_in), dtype),
            output: T.Tensor((n, c_out, out_d, out_h, out_w), dtype),
        ):
            body(image, filters, output, None)

        return without_bias

    return CompiledProgram(kernel())


_STEM_SPATIAL_TILE = 128
_STEM_VECTOR_ELEMS = 8


def conv3d_stem(n, c_in, d, h, w, c_out, has_bias, dtype):
    """Reuse three neighboring taps when aligned row tiles are at least 75% full."""
    args = (n, c_in, d, h, w, c_out, has_bias, dtype)
    padded_w = (w + _STEM_SPATIAL_TILE - 1) // _STEM_SPATIAL_TILE * _STEM_SPATIAL_TILE
    if w % _STEM_VECTOR_ELEMS or 4 * w < 3 * padded_w:
        return _conv3d_stem(*args, row_tile=False)

    def run(x, weight, *bias):
        aligned = x.data_ptr() % (2 * _STEM_VECTOR_ELEMS) == 0
        return _conv3d_stem(*args, row_tile=aligned)(x, weight, *bias)

    return run


@functools.lru_cache(maxsize=32)
def _conv3d_stem(n, c_in, d, h, w, c_out, has_bias, dtype, row_tile):
    block_m, block_n, block_k = 32, _STEM_SPATIAL_TILE, 32
    vector_elems = _STEM_VECTOR_ELEMS
    volume = d * h * w
    tiles_per_row = (w + block_n - 1) // block_n
    spatial_tiles = d * h * tiles_per_row if row_tile else (volume + block_n - 1) // block_n
    full_spatial = (w if row_tile else volume) % block_n == 0
    strip_count = c_in * 3
    tap_count = strip_count * 3

    @tilelang.jit(
        out_idx=[2],
        compile_flags=["-O3"],
        pass_configs={"tl.disable_warp_specialized": True, "tl.enable_async_copy": False},
    )
    def kernel():
        @T.macro
        def body(x, weight, output, bias):
            result = T.Tensor((n, c_out, d * h * w), dtype, output.data)
            with T.Kernel(spatial_tiles * (c_out // block_m), n, threads=128) as (block, batch):
                lhs = T.alloc_shared((block_m, block_k), dtype)
                rhs = T.alloc_shared((block_k, block_n), dtype)
                accum = T.alloc_fragment((block_m, block_n), "float32")
                epilogue = T.alloc_shared((block_m, block_n), dtype)
                halo = T.alloc_shared((strip_count, block_n + 2 * vector_elems), dtype)
                tile = block // (c_out // block_m)
                pixel_row = tile // tiles_per_row
                col_start = tile % tiles_per_row * block_n
                spatial = pixel_row * w + col_start if row_tile else tile * block_n
                channel = block % (c_out // block_m) * block_m
                T.clear(accum)
                for depth_tap in T.unroll(3):
                    if row_tile:
                        for strip, chunk in T.Parallel(strip_count, block_n // vector_elems + 2):
                            depth = pixel_row // h + depth_tap - 1
                            row = pixel_row % h + strip % 3 - 1
                            col = col_start + (chunk - 1) * vector_elems
                            if 0 <= depth < d and 0 <= row < h and 0 <= col < w:
                                for lane in T.vectorized(vector_elems):
                                    halo[strip, chunk * vector_elems + lane] = x[
                                        batch, strip // 3, depth, row, col + lane
                                    ]
                            else:
                                for lane in T.vectorized(vector_elems):
                                    halo[strip, chunk * vector_elems + lane] = T.cast(0, dtype)
                        for tap, pos in T.Parallel(block_k, block_n):
                            rhs[tap, pos] = T.if_then_else(
                                tap < tap_count,
                                halo[tap // 3, pos + tap % 3 + vector_elems - 1],
                                T.cast(0, dtype),
                            )
                    else:
                        for tap, pos in T.Parallel(block_k, block_n):
                            row_index = (spatial + pos) // w
                            pixel_col = (spatial + pos) % w
                            depth = row_index // h + depth_tap - 1
                            row = row_index % h + tap // 3 % 3 - 1
                            col = pixel_col + tap % 3 - 1
                            rhs[tap, pos] = T.if_then_else(
                                (tap < tap_count)
                                & (depth >= 0)
                                & (depth < d)
                                & (row >= 0)
                                & (row < h)
                                & (col >= 0)
                                & (col < w),
                                x[batch, tap // 9, depth, row, col],
                                T.cast(0, dtype),
                            )
                    for oc, tap in T.Parallel(block_m, block_k):
                        lhs[oc, tap] = T.if_then_else(
                            tap < tap_count,
                            weight[channel + oc, tap // 9, depth_tap, tap // 3 % 3, tap % 3],
                            T.cast(0, dtype),
                        )
                    T.gemm(lhs, rhs, accum)
                for oc, pos in T.Parallel(block_m, block_n):
                    if has_bias:
                        epilogue[oc, pos] = T.cast(
                            accum[oc, pos] + T.cast(bias[channel + oc], "float32"), dtype
                        )
                    else:
                        epilogue[oc, pos] = T.cast(accum[oc, pos], dtype)
                for oc, pos in T.Parallel(block_m, block_n):
                    within_tile = col_start + pos < w if row_tile else spatial + pos < volume
                    if full_spatial or within_tile:
                        result[batch, channel + oc, spatial + pos] = epilogue[oc, pos]

        if has_bias:

            @T.prim_func
            def with_bias(
                x: T.Tensor((n, c_in, d, h, w), dtype),
                weight: T.Tensor((c_out, c_in, 3, 3, 3), dtype),
                output: T.Tensor((n, c_out, d, h, w), dtype),
                bias: T.Tensor((c_out,), dtype),
            ):
                body(x, weight, output, bias)

            return with_bias

        @T.prim_func
        def without_bias(
            x: T.Tensor((n, c_in, d, h, w), dtype),
            weight: T.Tensor((c_out, c_in, 3, 3, 3), dtype),
            output: T.Tensor((n, c_out, d, h, w), dtype),
        ):
            body(x, weight, output, None)

        return without_bias

    return CompiledProgram(kernel())
