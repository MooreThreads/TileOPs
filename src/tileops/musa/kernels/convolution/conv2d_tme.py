"""MP31 dense Conv2d with a shared TME producer for both operands."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import current_target
from tileops._kernels.kernel_base import CompiledProgram


def conv2d_tme_schedule(shape, geometry, dtype):
    """Tile the aligned MP31 domain using the grid size and shared-memory budget."""
    if dtype not in ("float16", "bfloat16"):
        return None
    batch, channels, height, width, filters = shape
    kh, kw, sh, sw, ph, pw, dh, dw = geometry
    if channels % 64 or filters % 64:
        return None
    if max(kh, kw) > 128 or max(sh, sw, ph, pw, dh, dw) > 255:
        return None
    pixels = ((height + 2 * ph - dh * (kh - 1) - 1) // sh + 1) * (
        (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    )
    if min(pixels, height * width) < 32:
        return None
    if kh == kw == 1:
        if pixels < 64 and channels % 128 == 0:
            return 32, 64, 128, 128, 2, 1
        return None
    sm_count = current_target().sm_count
    if filters % 256 == 0 and batch * (pixels // 256) * (filters // 256) >= sm_count:
        stages = min(3, current_target().smem_budget // (2 * 64 * (256 + 256)))
        return 256, 256, 64, 512, stages, 1
    reduction = 128 if channels % 128 == 0 else 64
    tiles = batch * T.ceildiv(pixels, 64) * (filters // 64)
    spatial = 64 if pixels >= 64 and tiles >= T.ceildiv(sm_count, 4) else 32
    return spatial, 64, reduction, 128, 2, 1


def _persistent_cta_count(pixels, batch, filters, schedule, sm_count):
    bm, bn, _, consumers, _, splits = schedule
    tiles = batch * T.ceildiv(pixels, bm) * (filters // bn)
    if (
        consumers == 512
        and splits == 1
        and sm_count + T.ceildiv(sm_count, 2) <= tiles <= 2 * sm_count
    ):
        return sm_count
    return 0


def conv2d_tme_program(shape, geometry, dtype, has_bias, schedule):
    batch, channels, height, width, filters = shape
    kh, kw, sh, sw, ph, pw, dh, dw = geometry
    oh = (height + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    splits = schedule[-1]
    direct = schedule[3] == 512
    pointwise = kh == kw == 1
    persistent_ctas = _persistent_cta_count(
        oh * ow, batch, filters, schedule, current_target().sm_count
    )
    conv = CompiledProgram(
        conv2d_tme_kernel(shape, geometry, dtype, has_bias, schedule, True, direct, persistent_ctas)
    )
    pack_tile = 128 if height * width >= 128 else 32
    pack = (
        None if pointwise else CompiledProgram(conv2d_pack_kernel(shape, kh * kw, dtype, pack_tile))
    )

    def run(x, weight, bias=None):
        if pack is None:
            image = x.permute(0, 2, 3, 1).contiguous()
            filters_data = weight.view(filters, channels)
        else:
            image, filters_data = pack(
                x.view(batch, channels, -1), weight.view(filters, channels, -1)
            )
            image = image.view(batch, height, width, channels)
            filters_data = filters_data.view(filters, -1)
        if splits == 1:
            out = conv(image, filters_data, bias) if has_bias else conv(image, filters_data)
        else:
            out = conv(image, filters_data).sum(dim=0)
            if has_bias:
                out = out + bias.float()[None, :, None]
            out = out.to(x.dtype)
        return out.view(batch, filters, oh, ow)

    return run


@functools.lru_cache(maxsize=32)
def conv2d_pack_kernel(shape, taps, dtype, spatial_tile=64):
    batch, channels, height, width, filters = shape
    channel_tile = 32
    filter_tile = min(channels, 128)
    spatial = height * width
    spatial_tiles = T.ceildiv(spatial, spatial_tile)
    channel_tiles = channels // channel_tile
    image_ctas = batch * channel_tiles * spatial_tiles
    filter_tiles = T.ceildiv(channels, filter_tile)

    @tilelang.jit(out_idx=[2, 3], target="musa")
    def build():
        @T.prim_func
        def pack(
            x: T.Tensor((batch, channels, spatial), dtype),
            weight: T.Tensor((filters, channels, taps), dtype),
            image: T.Tensor((batch, spatial, channels), dtype),
            filter_data: T.Tensor((filters, taps, channels), dtype),
        ):
            with T.Kernel(image_ctas + filters * filter_tiles, threads=128) as tile:
                image_shared = T.alloc_shared((channel_tile, spatial_tile), dtype)
                weight_shared = T.alloc_shared((filter_tile, taps), dtype)
                T.annotate_layout(
                    {image_shared: tilelang.layout.make_swizzled_layout(image_shared)}
                )
                if tile < image_ctas:
                    batch_idx = tile // (channel_tiles * spatial_tiles)
                    channel = (tile // spatial_tiles % channel_tiles) * channel_tile
                    pixel = (tile % spatial_tiles) * spatial_tile
                    T.copy(x[batch_idx, channel, pixel], image_shared, disable_tma=True)
                    for row, col in T.Parallel(spatial_tile, channel_tile):
                        if pixel + row < spatial:
                            image[batch_idx, pixel + row, channel + col] = image_shared[col, row]
                else:
                    filter_idx = (tile - image_ctas) // filter_tiles
                    weight_channel = (tile - image_ctas) % filter_tiles * filter_tile
                    T.copy(weight[filter_idx, weight_channel, 0], weight_shared, disable_tma=True)
                    for tap, col in T.Parallel(taps, filter_tile):
                        if weight_channel + col < channels:
                            filter_data[filter_idx, tap, weight_channel + col] = weight_shared[
                                col, tap
                            ]

        return pack

    return build()


@functools.lru_cache(maxsize=64)
def conv2d_tme_kernel(
    shape, geometry, dtype, has_bias, schedule, transposed=False, direct=False, persistent_ctas=0
):
    batch_size, c_in, height, width, c_out = shape
    kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w = geometry
    oh = (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
    ow = (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
    bm, bn, bk, consumers, stages, splits = schedule
    pixels = batch_size * oh * ow
    filters_k = kernel_h * kernel_w * c_in
    split_k = T.ceildiv(filters_k // bk, splits)
    out_dtype = dtype if splits == 1 else "float32"
    producer = consumers // 128
    consumer_groups = tuple(range(producer))
    output_tile = (bn, bm) if transposed else (bm, bn)
    output_shape = (splits, batch_size, c_out, oh * ow) if transposed else (splits, pixels, c_out)
    spatial_count = oh * ow if transposed else pixels
    grid_z = batch_size * splits if transposed else splits
    spatial_tiles = T.ceildiv(spatial_count, bm)
    filter_tiles = c_out // bn
    total_tiles = spatial_tiles * filter_tiles * grid_z
    if persistent_ctas:
        launch_x, launch_y, launch_z = persistent_ctas, 1, 1
        waves = T.ceildiv(total_tiles, persistent_ctas)
    else:
        launch_x, launch_y, launch_z = spatial_tiles, filter_tiles, grid_z
        waves = 1

    @tilelang.jit(
        out_idx=[2],
        target="musa",
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={"tl.disable_thread_storage_sync": True},
    )
    def build():
        @T.macro
        def body(x, weight, out, bias):
            with T.Kernel(
                launch_x,
                launch_y,
                launch_z,
                threads=consumers + 128,
            ) as (spatial, filters, batch_part):
                lhs = T.alloc_shared((stages, bm, bk), dtype)
                rhs = T.alloc_shared((stages, bn, bk), dtype)
                result = T.alloc_shared(output_tile, out_dtype)
                acc = T.alloc_fragment(output_tile, "float32")
                ready = T.alloc_barrier([128] * stages)
                free = T.alloc_barrier([consumers] * stages)
                stored = T.alloc_barrier(consumers)
                for wave in T.serial(waves):
                    tile = spatial + wave * persistent_ctas
                    if not persistent_ctas or tile < total_tiles:
                        row = (tile % spatial_tiles if persistent_ctas else spatial) * bm
                        oc = (
                            tile // spatial_tiles % filter_tiles if persistent_ctas else filters
                        ) * bn
                        batch_idx = (
                            tile // (spatial_tiles * filter_tiles)
                            if persistent_ctas
                            else batch_part
                        )
                        part = batch_idx % splits
                        batch = batch_idx // splits if transposed else row // (oh * ow)
                        with T.ws(producer):
                            for step in T.serial(split_k):
                                kk = (part * split_k + step) * bk
                                tap = kk // c_in
                                turn = wave * split_k + step
                                slot = turn % stages
                                phase = (turn // stages) % 2
                                T.barrier_wait(free[slot], phase ^ 1)
                                T.c2d_im2col_2d(
                                    x,
                                    lhs[slot, :, :],
                                    kk % c_in,
                                    row % ow,
                                    row // ow % oh,
                                    batch,
                                    bk,
                                    bm,
                                    tap // kernel_w,
                                    tap % kernel_w,
                                    ow,
                                    oh,
                                    stride_w,
                                    stride_h,
                                    dilation_w,
                                    dilation_h,
                                    pad_w,
                                    pad_h,
                                    barrier=ready[slot],
                                )
                                T.tma_copy(
                                    weight[oc : oc + bn, kk : kk + bk],
                                    rhs[slot, :, :],
                                    barrier=ready[slot],
                                )
                                T.barrier_arrive(ready[slot])
                        with T.ws(*consumer_groups):
                            T.clear(acc)
                            for step in T.serial(split_k):
                                turn = wave * split_k + step
                                slot = turn % stages
                                phase = (turn // stages) % 2
                                T.barrier_wait(ready[slot], phase)
                                if transposed:
                                    T.gemm(rhs[slot, :, :], lhs[slot, :, :], acc, transpose_B=True)
                                else:
                                    T.gemm(lhs[slot, :, :], rhs[slot, :, :], acc, transpose_B=True)
                                T.barrier_arrive(free[slot])
                            if has_bias and splits == 1:
                                for first, second in T.Parallel(*output_tile):
                                    channel = first if transposed else second
                                    acc[first, second] = acc[first, second] + T.cast(
                                        bias[oc + channel], "float32"
                                    )
                            if direct:
                                if transposed:
                                    T.copy(acc, out[part, batch, oc : oc + bn, row : row + bm])
                                else:
                                    T.copy(acc, out[part, row : row + bm, oc : oc + bn])
                            else:
                                T.copy(acc, result)
                                T.barrier_arrive(stored[0])
                                T.barrier_wait(stored[0], 0)
                                if transposed:
                                    T.copy(result, out[part, batch, oc : oc + bn, row : row + bm])
                                else:
                                    T.copy(result, out[part, row : row + bm, oc : oc + bn])

        if has_bias and splits == 1:

            @T.prim_func
            def with_bias(
                x: T.Tensor((batch_size, height, width, c_in), dtype),
                weight: T.Tensor((c_out, filters_k), dtype),
                out: T.Tensor(output_shape, out_dtype),
                bias: T.Tensor((c_out,), dtype),
            ):
                body(x, weight, out, bias)

            return with_bias

        @T.prim_func
        def no_bias(
            x: T.Tensor((batch_size, height, width, c_in), dtype),
            weight: T.Tensor((c_out, filters_k), dtype),
            out: T.Tensor(output_shape, out_dtype),
        ):
            body(x, weight, out, None)

        return no_bias

    return build()
