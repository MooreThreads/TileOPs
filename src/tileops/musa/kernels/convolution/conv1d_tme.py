"""TME implicit-GEMM schedules for dense audio convolutions."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.convolution.conv1d import Conv1dUnitStrideKernel
from tileops._kernels.kernel_base import CompiledProgram


def _schedule(batch, channels, length, filters, taps, sm_count):
    steps = taps * tilelang.cdiv(channels, 64)
    if channels % 16 or filters % 64 or not 2 <= steps <= 32:
        return None
    output_l = length - taps + 1
    if filters % 128 == 0 and steps <= 8:
        grid = batch * tilelang.cdiv(output_l, 256) * (filters // 128)
        if grid >= sm_count:
            return (256, 128, 256)
    grid = batch * tilelang.cdiv(output_l, 128) * (filters // 64)
    return (128, 64, 128) if grid >= sm_count // 4 else None


@functools.lru_cache(maxsize=4)
def _pack(shape, dtype):
    batch, channels, length, filters, taps = shape
    channel_pad = -(-channels // 64) * 64
    spatial_tile, channel_tile, filter_tile = 128, 16, 8
    spatial_tiles = -(-length // spatial_tile)
    image_tiles = spatial_tiles * (channels // channel_tile)
    image_ctas = batch * image_tiles

    @tilelang.jit(out_idx=[2, 3], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
    def kernel():
        @T.prim_func
        def run(
            x: T.Tensor((batch, channels, length), dtype),
            weight: T.Tensor((filters, channels, taps), dtype),
            image: T.Tensor((batch, length, channels), dtype),
            packed_weight: T.Tensor((filters, taps * channel_pad), dtype),
        ):
            with T.Kernel(image_ctas + filters // filter_tile, threads=128) as tile:
                shared = T.alloc_shared((channel_tile, spatial_tile), dtype)
                if tile < image_ctas:
                    request = tile // image_tiles
                    channel = tile % image_tiles // spatial_tiles * channel_tile
                    position = tile % spatial_tiles * spatial_tile
                    T.copy(x[request, channel, position], shared, disable_tma=True)
                    for pos, chan in T.Parallel(spatial_tile, channel_tile):
                        if position + pos < length:
                            image[request, position + pos, channel + chan] = shared[chan, pos]
                else:
                    first_filter = (tile - image_ctas) * filter_tile
                    for filt, tap, chan in T.Parallel(filter_tile, taps, channel_pad):
                        packed_weight[first_filter + filt, tap * channel_pad + chan] = (
                            T.if_then_else(
                                chan < channels,
                                weight[first_filter + filt, chan, tap],
                                T.cast(0, dtype),
                            )
                        )

        return run

    return CompiledProgram(kernel())


@functools.lru_cache(maxsize=8)
def _convolve(shape, tile, dtype, has_bias):
    batch, channels, length, filters, taps = shape
    output_l = length - taps + 1
    spatial_tile, filter_tile, threads = tile
    block_k = 64
    channel_tiles = -(-channels // block_k)
    steps = taps * channel_tiles
    packed_k = steps * block_k

    @tilelang.jit(
        out_idx=[2],
        target="musa",
        compile_flags=["-O2", "-Od3", "-DENABLE_BF16"],
        pass_configs={"tl.disable_warp_specialized": True},
    )
    def kernel():
        @T.macro
        def load(image, packed_weight, lhs, rhs, ready, slot, request, pos, filt, step):
            T.c2d_im2col_1d(
                image,
                lhs,
                step % channel_tiles * block_k,
                pos,
                request,
                block_k,
                spatial_tile,
                step // channel_tiles,
                output_l,
                taps,
                1,
                1,
                0,
                barrier=ready[slot],
            )
            T.tma_copy(
                packed_weight[filt : filt + filter_tile, step * block_k : (step + 1) * block_k],
                rhs,
                barrier=ready[slot],
            )
            T.barrier_arrive(ready[slot])

        @T.macro
        def body(image, packed_weight, output, bias):
            with T.Kernel(
                T.ceildiv(output_l, spatial_tile), filters // filter_tile, batch, threads=threads
            ) as (bx, by, request):
                lhs = T.alloc_shared((2, spatial_tile, block_k), dtype)
                rhs = T.alloc_shared((2, filter_tile, block_k), dtype)
                acc = T.alloc_fragment((spatial_tile, filter_tile), "float32")
                ready = T.alloc_barrier([threads, threads])
                pos = bx * spatial_tile
                filt = by * filter_tile
                T.clear(acc)
                load(
                    image,
                    packed_weight,
                    lhs[0, :, :],
                    rhs[0, :, :],
                    ready,
                    0,
                    request,
                    pos,
                    filt,
                    0,
                )
                for step in T.unroll(steps, explicit=True):
                    slot = step % 2
                    if step < steps - 1:
                        next_slot = 1 - slot
                        load(
                            image,
                            packed_weight,
                            lhs[next_slot, :, :],
                            rhs[next_slot, :, :],
                            ready,
                            next_slot,
                            request,
                            pos,
                            filt,
                            step + 1,
                        )
                    T.barrier_wait(ready[slot], step // 2 % 2)
                    T.gemm(lhs[slot, :, :], rhs[slot, :, :], acc, transpose_B=True, wg_wait=0)
                for row, col in T.Parallel(spatial_tile, filter_tile):
                    if pos + row < output_l:
                        if has_bias:
                            output[request, filt + col, pos + row] = T.cast(
                                acc[row, col] + T.cast(bias[filt + col], "float32"),
                                dtype,
                            )
                        else:
                            output[request, filt + col, pos + row] = T.cast(acc[row, col], dtype)

        if has_bias:

            @T.prim_func
            def run_bias(
                image: T.Tensor((batch, length, channels), dtype),
                packed_weight: T.Tensor((filters, packed_k), dtype),
                output: T.Tensor((batch, filters, output_l), dtype),
                bias: T.Tensor((filters,), dtype),
            ):
                body(image, packed_weight, output, bias)

            return run_bias

        @T.prim_func
        def run(
            image: T.Tensor((batch, length, channels), dtype),
            packed_weight: T.Tensor((filters, packed_k), dtype),
            output: T.Tensor((batch, filters, output_l), dtype),
        ):
            body(image, packed_weight, output, None)

        return run

    return CompiledProgram(kernel())


def conv1d_unit_stride_forward(self, x, weight, bias=None):
    call = self.call
    if (call.pad_left, call.pad_right, call.dilation_l) == (0, 0, 1) and call.dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        shape = (call.n, call.c_in, call.l_in, call.c_out, call.kernel_l)
        tile = _schedule(*shape, self.build_target.sm_count)
        if tile:
            image, packed_weight = _pack(shape, self.dtype_str)(x, weight)
            convolve = _convolve(shape, tile, self.dtype_str, call.has_bias)
            return (
                convolve(image, packed_weight, bias)
                if call.has_bias
                else convolve(image, packed_weight)
            )
    return Conv1dUnitStrideKernel.forward(self, x, weight, bias)
