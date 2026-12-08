import atexit
import ctypes
import functools
import os
import weakref

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.fft import FFTC2CFwdInterface
from tileops._kernels.fft.plans import _pass_tables
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.fft.axis_cached import cached_axis
from tileops.musa.kernels.fft.axis_coalesced import coalesced_axis
from tileops.musa.kernels.fft.axis_mixed import mixed_axis
from tileops.musa.kernels.fft.radix8 import fft_radix8
from tileops.musa.kernels.fft.radix16 import fft_radix16

_STAGED_INSTANCES = weakref.WeakSet()


def _release_staged_fft_tables():
    for kernel in list(_STAGED_INSTANCES):
        kernel._tables.clear()
        kernel._square_tables.clear()
    _bit_reverse.cache_clear()
    _butterfly.cache_clear()
    _butterfly_fused.cache_clear()
    _initial_tile_fft.cache_clear()
    _square_axis_fft.cache_clear()
    _square_twiddle_table.cache_clear()
    cached_axis.cache_clear()
    coalesced_axis.cache_clear()
    mixed_axis.cache_clear()
    fft_radix8.cache_clear()
    fft_radix16.cache_clear()
    try:
        mufft = ctypes.CDLL("libmufft.so", mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    except OSError:
        return
    cleanup = mufft.mtfft_cleanup
    cleanup.argtypes = []
    cleanup.restype = ctypes.c_int
    status = cleanup()
    if status != 0:
        raise RuntimeError(f"MuFFT plan-cache cleanup failed with status {status}")


atexit.register(_release_staged_fft_tables)


@functools.lru_cache(maxsize=128)
def _bit_reverse(n, real_dtype):
    bits = n.bit_length() - 1

    @tilelang.jit(out_idx=[])
    def build():
        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            source: T.Tensor((batch, n, 2), real_dtype), output: T.Tensor((batch, n, 2), real_dtype)
        ):
            with T.Kernel(batch, T.ceildiv(n, 256), threads=128) as (row, block):
                for offset in T.Parallel(256):
                    index = block * 256 + offset
                    if index < n:
                        reverse = T.alloc_var("int32", 0)
                        for bit in T.serial(bits):
                            reverse = reverse * 2 + ((index >> bit) & 1)
                        output[row, index, 0] = source[row, reverse, 0]
                        output[row, index, 1] = source[row, reverse, 1]

        return main

    return build()


@functools.lru_cache(maxsize=512)
def _butterfly(n, real_dtype, length):
    half = length // 2

    @tilelang.jit(out_idx=[])
    def build():
        batch = T.dynamic("batch")
        size = T.dynamic("size")

        @T.prim_func
        def main(
            source: T.Tensor((batch, size, 2), real_dtype),
            twiddle: T.Tensor((size, 2), real_dtype),
            output: T.Tensor((batch, size, 2), real_dtype),
        ):
            with T.Kernel(batch, T.ceildiv(size // 2, 256), threads=128) as (row, block):
                for offset in T.Parallel(256):
                    butterfly = block * 256 + offset
                    if butterfly < size // 2:
                        group = butterfly // half
                        element = butterfly % half
                        first = group * length + element
                        second = first + half
                        twiddle_index = element * (size // length)
                        first_real = source[row, first, 0]
                        first_imag = source[row, first, 1]
                        second_real = source[row, second, 0]
                        second_imag = source[row, second, 1]
                        wr = twiddle[twiddle_index, 0]
                        wi = twiddle[twiddle_index, 1]
                        product_real = second_real * wr - second_imag * wi
                        product_imag = second_real * wi + second_imag * wr
                        output[row, first, 0] = first_real + product_real
                        output[row, first, 1] = first_imag + product_imag
                        output[row, second, 0] = first_real - product_real
                        output[row, second, 1] = first_imag - product_imag

        return main

    return build()


@functools.lru_cache(maxsize=128)
def _butterfly_fused(n, real_dtype, length):
    """Fuse four radix-2 stages while values stay in local memory."""

    half = length // 2

    @tilelang.jit(out_idx=[])
    def build():
        batch = T.dynamic("batch")
        size = T.dynamic("size")

        @T.macro
        def pair(values, twiddle, lane, width, index):
            first_idx = (index // width) * (width * 2) + index % width
            second_idx = first_idx + width
            element = lane + (first_idx % width) * half
            twiddle_index = element * (size // (length * width))
            first_real = T.alloc_var(real_dtype, values[first_idx, 0])
            first_imag = T.alloc_var(real_dtype, values[first_idx, 1])
            second_real = T.alloc_var(real_dtype, values[second_idx, 0])
            second_imag = T.alloc_var(real_dtype, values[second_idx, 1])
            wr = twiddle[twiddle_index, 0]
            wi = twiddle[twiddle_index, 1]
            product_real = second_real * wr - second_imag * wi
            product_imag = second_real * wi + second_imag * wr
            values[first_idx, 0] = first_real + product_real
            values[first_idx, 1] = first_imag + product_imag
            values[second_idx, 0] = first_real - product_real
            values[second_idx, 1] = first_imag - product_imag

        @T.macro
        def stage(values, twiddle, lane, width):
            pair(values, twiddle, lane, width, 0)
            pair(values, twiddle, lane, width, 1)
            pair(values, twiddle, lane, width, 2)
            pair(values, twiddle, lane, width, 3)
            pair(values, twiddle, lane, width, 4)
            pair(values, twiddle, lane, width, 5)
            pair(values, twiddle, lane, width, 6)
            pair(values, twiddle, lane, width, 7)

        @T.prim_func
        def main(
            source: T.Tensor((batch, size, 2), real_dtype),
            twiddle: T.Tensor((size, 2), real_dtype),
            output: T.Tensor((batch, size, 2), real_dtype),
        ):
            with T.Kernel(batch, T.ceildiv(size // 16, 256), threads=128) as (row, block):
                for offset in T.Parallel(256):
                    work = block * 256 + offset
                    if work < size // 16:
                        group = work // half
                        lane = work % half
                        base = group * (length * 8) + lane
                        values = T.alloc_local((16, 2), real_dtype)
                        for value_idx in T.unroll(16):
                            source_idx = base + value_idx * half
                            values[value_idx, 0] = source[row, source_idx, 0]
                            values[value_idx, 1] = source[row, source_idx, 1]
                        stage(values, twiddle, lane, 1)
                        stage(values, twiddle, lane, 2)
                        stage(values, twiddle, lane, 4)
                        stage(values, twiddle, lane, 8)
                        for value_idx in T.unroll(16):
                            output_idx = base + value_idx * half
                            output[row, output_idx, 0] = values[value_idx, 0]
                            output[row, output_idx, 1] = values[value_idx, 1]

        return main

    return build()


@functools.lru_cache(maxsize=128)
def _initial_tile_fft(n, real_dtype, tile_bits=8):
    """Bit reverse and the tile's radix-2 stages in shared memory."""
    bits = n.bit_length() - 1
    tile = 1 << tile_bits
    threads = 256 if tile_bits > 8 else 128
    paired = tile_bits >= 10 and tile_bits % 2 == 0
    planes = 1 if paired else 2
    shared_passes = tile_bits // 2 if paired else tile_bits

    @tilelang.jit(out_idx=[], pass_configs={"tl.enable_async_copy": False})
    def build():
        batch = T.dynamic("batch")

        @T.macro
        def reg_pair(registers, twiddle, root, first, second, unit, quarter):
            ar = T.alloc_var(real_dtype, registers[first, 0])
            ai = T.alloc_var(real_dtype, registers[first, 1])
            br = T.alloc_var(real_dtype, registers[second, 0])
            bi = T.alloc_var(real_dtype, registers[second, 1])
            wr = twiddle[root, 0]
            wi = twiddle[root, 1]
            pr = T.alloc_var(
                real_dtype,
                T.if_then_else(unit, br, T.if_then_else(quarter, br * wr + bi, br * wr - bi * wi)),
            )
            pi = T.alloc_var(
                real_dtype,
                T.if_then_else(unit, bi, T.if_then_else(quarter, -br + bi * wr, br * wi + bi * wr)),
            )
            registers[first, 0] = ar + pr
            registers[first, 1] = ai + pi
            registers[second, 0] = ar - pr
            registers[second, 1] = ai - pi

        @T.macro
        def paired_stage(values, twiddle, p):
            for pair in T.Parallel(tile // 4):
                j = pair % p
                base = (pair // p) * (4 * p) + j
                registers = T.alloc_local((4, 2), real_dtype)
                for element in T.unroll(4):
                    registers[element, 0] = values[0, base + element * p, 0]
                    registers[element, 1] = values[0, base + element * p, 1]
                reg_pair(registers, twiddle, j * (n // (2 * p)), 0, 1, p == 1, False)
                reg_pair(registers, twiddle, j * (n // (2 * p)), 2, 3, p == 1, False)
                reg_pair(registers, twiddle, j * (n // (4 * p)), 0, 2, p == 1, False)
                reg_pair(registers, twiddle, (j + p) * (n // (4 * p)), 1, 3, False, p == 1)
                for element in T.unroll(4):
                    values[0, base + element * p, 0] = registers[element, 0]
                    values[0, base + element * p, 1] = registers[element, 1]
            T.sync_threads()

        @T.prim_func
        def main(
            source: T.Tensor((batch, n, 2), real_dtype),
            twiddle: T.Tensor((n, 2), real_dtype),
            output: T.Tensor((batch, n, 2), real_dtype),
        ):
            with T.Kernel(batch, n // tile, threads=threads) as (row, block):
                values = T.alloc_shared((planes, tile, 2), real_dtype)
                if paired:
                    for group in T.Parallel(tile // 4):
                        index = block * (tile // 4) + group
                        reverse = T.alloc_var("int32", 0)
                        for bit in T.unroll(bits - 2):
                            reverse = reverse * 2 + ((index >> bit) & 1)
                        registers = T.alloc_local((4, 2), real_dtype)
                        for element in T.unroll(4):
                            source_index = reverse + (
                                ((element & 1) * 2 + (element >> 1)) * (n // 4)
                            )
                            registers[element, 0] = source[row, source_index, 0]
                            registers[element, 1] = source[row, source_index, 1]
                        reg_pair(registers, twiddle, 0, 0, 1, True, False)
                        reg_pair(registers, twiddle, 0, 2, 3, True, False)
                        reg_pair(registers, twiddle, 0, 0, 2, True, False)
                        reg_pair(registers, twiddle, n // 4, 1, 3, False, True)
                        for element in T.unroll(4):
                            values[0, group * 4 + element, 0] = registers[element, 0]
                            values[0, group * 4 + element, 1] = registers[element, 1]
                    T.sync_threads()
                    if tile_bits >= 4:
                        paired_stage(values, twiddle, 4)
                    if tile_bits >= 6:
                        paired_stage(values, twiddle, 16)
                    if tile_bits >= 8:
                        paired_stage(values, twiddle, 64)
                    if tile_bits >= 10:
                        paired_stage(values, twiddle, 256)
                    if tile_bits >= 12:
                        paired_stage(values, twiddle, 1024)
                else:
                    for offset in T.Parallel(tile):
                        index = block * tile + offset
                        reverse = T.alloc_var("int32", 0)
                        for bit in T.unroll(bits):
                            reverse = reverse * 2 + ((index >> bit) & 1)
                        values[0, offset, 0] = source[row, reverse, 0]
                        values[0, offset, 1] = source[row, reverse, 1]
                    T.sync_threads()
                    for stage in T.unroll(tile_bits):
                        for pair in T.Parallel(tile // 2):
                            half = 1 << stage
                            element = pair % half
                            first = (pair // half) * (half * 2) + element
                            second = first + half
                            first_real = T.alloc_var(real_dtype, values[stage % 2, first, 0])
                            first_imag = T.alloc_var(real_dtype, values[stage % 2, first, 1])
                            second_real = T.alloc_var(real_dtype, values[stage % 2, second, 0])
                            second_imag = T.alloc_var(real_dtype, values[stage % 2, second, 1])
                            wr = twiddle[element * (n // (half * 2)), 0]
                            wi = twiddle[element * (n // (half * 2)), 1]
                            product_real = second_real * wr - second_imag * wi
                            product_imag = second_real * wi + second_imag * wr
                            values[1 - stage % 2, first, 0] = first_real + product_real
                            values[1 - stage % 2, first, 1] = first_imag + product_imag
                            values[1 - stage % 2, second, 0] = first_real - product_real
                            values[1 - stage % 2, second, 1] = first_imag - product_imag
                        T.sync_threads()
                for offset in T.Parallel(tile):
                    output[row, block * tile + offset, 0] = values[
                        (shared_passes % 2) % planes, offset, 0
                    ]
                    output[row, block * tile + offset, 1] = values[
                        (shared_passes % 2) % planes, offset, 1
                    ]

        return main

    return build()


@functools.lru_cache(maxsize=128)
def _square_twiddle_table(n, real_dtype):
    axis = 1 << ((n.bit_length() - 1) // 2)

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            circle: T.Tensor((n, 2), real_dtype),
            table: T.Tensor((n + axis // 2, 2), real_dtype),
        ):
            with T.Kernel(T.ceildiv(n, 256), threads=128) as block:
                for offset in T.Parallel(256):
                    index = block * 256 + offset
                    if index < n:
                        root = (index // axis) * (index % axis)
                        table[index, 0] = circle[root, 0]
                        table[index, 1] = circle[root, 1]
                    if index < axis // 2:
                        table[n + index, 0] = circle[index * axis, 0]
                        table[n + index, 1] = circle[index * axis, 1]

        return main

    return build()


@functools.lru_cache(maxsize=128)
def _square_axis_fft(n, real_dtype, first_axis):
    """One axis of a square Cooley-Tukey plan, with coalesced column loads."""
    axis = 1 << ((n.bit_length() - 1) // 2)
    bits = axis.bit_length() - 1
    transforms = 8 if real_dtype == "float32" else 4

    @tilelang.jit(out_idx=[], pass_configs={"tl.enable_async_copy": False})
    def build():
        batch = T.dynamic("batch")

        @T.macro
        def paired_stage(values, roots, p):
            for transform, pair in T.Parallel(transforms, axis // 4):
                j = pair % p
                base = (pair // p) * (4 * p) + j
                x0r = T.alloc_var(real_dtype, values[transform, base, 0])
                x0i = T.alloc_var(real_dtype, values[transform, base, 1])
                x1r = T.alloc_var(real_dtype, values[transform, base + p, 0])
                x1i = T.alloc_var(real_dtype, values[transform, base + p, 1])
                x2r = T.alloc_var(real_dtype, values[transform, base + 2 * p, 0])
                x2i = T.alloc_var(real_dtype, values[transform, base + 2 * p, 1])
                x3r = T.alloc_var(real_dtype, values[transform, base + 3 * p, 0])
                x3i = T.alloc_var(real_dtype, values[transform, base + 3 * p, 1])
                wsr = roots[j * (axis // (2 * p)), 0]
                wsi = roots[j * (axis // (2 * p)), 1]
                t1r = T.alloc_var(real_dtype, T.if_then_else(p == 1, x1r, x1r * wsr - x1i * wsi))
                t1i = T.alloc_var(real_dtype, T.if_then_else(p == 1, x1i, x1r * wsi + x1i * wsr))
                t3r = T.alloc_var(real_dtype, T.if_then_else(p == 1, x3r, x3r * wsr - x3i * wsi))
                t3i = T.alloc_var(real_dtype, T.if_then_else(p == 1, x3i, x3r * wsi + x3i * wsr))
                u0r = T.alloc_var(real_dtype, x0r + t1r)
                u0i = T.alloc_var(real_dtype, x0i + t1i)
                u1r = T.alloc_var(real_dtype, x0r - t1r)
                u1i = T.alloc_var(real_dtype, x0i - t1i)
                v0r = T.alloc_var(real_dtype, x2r + t3r)
                v0i = T.alloc_var(real_dtype, x2i + t3i)
                v1r = T.alloc_var(real_dtype, x2r - t3r)
                v1i = T.alloc_var(real_dtype, x2i - t3i)
                w0r = roots[j * (axis // (4 * p)), 0]
                w0i = roots[j * (axis // (4 * p)), 1]
                w1r = roots[(j + p) * (axis // (4 * p)), 0]
                w1i = roots[(j + p) * (axis // (4 * p)), 1]
                q0r = T.alloc_var(real_dtype, T.if_then_else(p == 1, v0r, v0r * w0r - v0i * w0i))
                q0i = T.alloc_var(real_dtype, T.if_then_else(p == 1, v0i, v0r * w0i + v0i * w0r))
                q1r = T.alloc_var(
                    real_dtype,
                    T.if_then_else(p == 1, v1r * w1r + v1i, v1r * w1r - v1i * w1i),
                )
                q1i = T.alloc_var(
                    real_dtype,
                    T.if_then_else(p == 1, -v1r + v1i * w1r, v1r * w1i + v1i * w1r),
                )
                values[transform, base, 0] = u0r + q0r
                values[transform, base, 1] = u0i + q0i
                values[transform, base + p, 0] = u1r + q1r
                values[transform, base + p, 1] = u1i + q1i
                values[transform, base + 2 * p, 0] = u0r - q0r
                values[transform, base + 2 * p, 1] = u0i - q0i
                values[transform, base + 3 * p, 0] = u1r - q1r
                values[transform, base + 3 * p, 1] = u1i - q1i
            T.sync_threads()

        @T.prim_func
        def main(
            source: T.Tensor((batch, n, 2), real_dtype),
            twiddle: T.Tensor((n, 2), real_dtype),
            output: T.Tensor((batch, n, 2), real_dtype),
        ):
            with T.Kernel(batch, axis // transforms, threads=128) as (row, block):
                values = T.alloc_shared((transforms, axis + 1, 2), real_dtype)
                roots = T.alloc_shared((axis // 2, 2), real_dtype)
                for element in T.Parallel(axis // 2):
                    root = element * axis
                    roots[element, 0] = twiddle[root, 0]
                    roots[element, 1] = twiddle[root, 1]
                if first_axis:
                    for offset, transform in T.Parallel(axis, transforms):
                        reverse = T.alloc_var("int32", 0)
                        for bit in T.unroll(bits):
                            reverse = reverse * 2 + ((offset >> bit) & 1)
                        column = block * transforms + transform
                        index = reverse * axis + column
                        values[transform, offset, 0] = source[row, index, 0]
                        values[transform, offset, 1] = source[row, index, 1]
                else:
                    for transform, offset in T.Parallel(transforms, axis):
                        reverse = T.alloc_var("int32", 0)
                        for bit in T.unroll(bits):
                            reverse = reverse * 2 + ((offset >> bit) & 1)
                        column = block * transforms + transform
                        index = column * axis + offset
                        real = source[row, index, 0]
                        imag = source[row, index, 1]
                        root = column * offset
                        wr = twiddle[root, 0]
                        wi = twiddle[root, 1]
                        values[transform, reverse, 0] = real * wr - imag * wi
                        values[transform, reverse, 1] = real * wi + imag * wr
                T.sync_threads()
                if bits >= 2:
                    paired_stage(values, roots, 1)
                if bits >= 4:
                    paired_stage(values, roots, 4)
                if bits >= 6:
                    paired_stage(values, roots, 16)
                if bits >= 8:
                    paired_stage(values, roots, 64)
                if bits >= 10:
                    paired_stage(values, roots, 256)
                if bits % 2:
                    for transform, pair in T.Parallel(transforms, axis // 2):
                        first_real = T.alloc_var(real_dtype, values[transform, pair, 0])
                        first_imag = T.alloc_var(real_dtype, values[transform, pair, 1])
                        second_real = T.alloc_var(
                            real_dtype, values[transform, pair + axis // 2, 0]
                        )
                        second_imag = T.alloc_var(
                            real_dtype, values[transform, pair + axis // 2, 1]
                        )
                        wr = roots[pair, 0]
                        wi = roots[pair, 1]
                        product_real = second_real * wr - second_imag * wi
                        product_imag = second_real * wi + second_imag * wr
                        values[transform, pair, 0] = first_real + product_real
                        values[transform, pair, 1] = first_imag + product_imag
                        values[transform, pair + axis // 2, 0] = first_real - product_real
                        values[transform, pair + axis // 2, 1] = first_imag - product_imag
                    T.sync_threads()
                for offset, transform in T.Parallel(axis, transforms):
                    output[row, offset * axis + block * transforms + transform, 0] = values[
                        transform, offset, 0
                    ]
                    output[row, offset * axis + block * transforms + transform, 1] = values[
                        transform, offset, 1
                    ]

        return main

    return build()


def _register_axis_plan(bits, complex_bytes, shared_bytes):
    """Fit two equal radix butterflies per square axis within the CTA's resources."""
    if bits % 4:
        return None
    radix_bits = bits // 4
    radix = 1 << radix_bits
    axis = radix * radix
    cta_threads = 128
    cols = min(axis, cta_threads // radix)
    if not cols:
        return None
    if complex_bytes == 8:
        output_cols = min(axis, 2 * cols)
        if axis * output_cols * complex_bytes <= shared_bytes:
            return coalesced_axis, radix_bits, cols, output_cols
    elif axis // 2 >= 2 * cta_threads:
        if (axis * cols + axis // 2) * complex_bytes <= shared_bytes:
            return cached_axis, radix_bits, cols, cols
    return None


def _mixed_axis_columns(axis_bits, shared_bytes):
    """Pack a balanced radix split into four warps with at least 64 B per column group."""
    largest_radix = 1 << ((axis_bits + 1) // 2)
    cols = min(1 << axis_bits, 128 // largest_radix)
    if cols >= 8 and (1 << axis_bits) * cols * torch.complex64.itemsize <= shared_bytes:
        return cols
    return None


class MusaStagedFFTKernel(Kernel, FFTC2CFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    preferred_over = frozenset({"one_cta_musa", "four_step_musa"})

    @classmethod
    def refusal(cls, call):
        if call.n < 1024:
            return "smaller transforms use the existing single-CTA kernel"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call):
        index = call.device.index if call.device is not None else None
        return (call.n, call.dtype, index), lambda: cls(call.n, call.dtype, device_index=index)

    def __init__(self, n, dtype, device_index=None):
        super().__init__(device_index=device_index)
        self.n = n
        self.dtype = dtype
        self.real_dtype = "float32" if dtype == torch.complex64 else "float64"
        self.bits = n.bit_length() - 1
        complex_bytes = dtype.itemsize
        shared_bytes = self.build_target.smem_budget
        radix_bits = 3 if self.real_dtype == "float32" else 4
        stages, remainder = divmod(self.bits, radix_bits)
        self._single_cta = None
        if not remainder and n * complex_bytes <= shared_bytes and n >> radix_bits <= 1024:
            builder = fft_radix8 if self.real_dtype == "float32" else fft_radix16
            self._single_cta = builder, stages
        self._register_axis = _register_axis_plan(self.bits, complex_bytes, shared_bytes)
        axis = 1 << (self.bits // 2)
        transforms = 8 if self.real_dtype == "float32" else 4
        self._shared_axis = (
            self.bits % 2 == 0
            and 128 <= axis <= 1 << 10
            and (transforms * (axis + 1) + axis // 2) * complex_bytes <= shared_bytes
        )
        self._mixed_axis_cols = (
            _mixed_axis_columns(self.bits // 2, shared_bytes)
            if self._shared_axis and dtype == torch.complex64 and self._register_axis is None
            else None
        )
        self._tables = {}
        self._square_tables = {}
        _STAGED_INSTANCES.add(self)

    def forward(self, x):
        device = x.device
        if device not in self._tables:
            self._tables[device] = _pass_tables(self.n, self.dtype, device)[0]
        twiddle = self._tables[device]

        def transform(source):
            first = torch.empty_like(source)
            batch = source.shape[0]
            if self._single_cta is not None:
                builder, stages = self._single_cta
                builder(batch, stages)(source, twiddle, first)
                return first
            bits = self.bits
            if 10 <= bits <= 12 and bits % 2 == 0:
                _initial_tile_fft(self.n, self.real_dtype, bits)(source, twiddle, first)
                return first
            second = torch.empty_like(source)
            if self._register_axis is not None:
                builder, radix_bits, first_cols, second_cols = self._register_axis
                axis_table = twiddle
                if builder is cached_axis:
                    axis = 1 << (bits // 2)
                    if device not in self._square_tables:
                        table = torch.empty(
                            (self.n + axis // 2, 2), dtype=twiddle.dtype, device=device
                        )
                        _square_twiddle_table(self.n, self.real_dtype)(twiddle, table)
                        self._square_tables[device] = table
                    axis_table = self._square_tables[device]
                builder(batch, radix_bits, first_cols, True)(source, axis_table, first)
                builder(batch, radix_bits, second_cols, False)(first, axis_table, second)
                return second
            if self._mixed_axis_cols is not None:
                axis_bits = bits // 2
                inner_bits = axis_bits // 2
                mixed_axis(axis_bits, inner_bits, self._mixed_axis_cols, True)(
                    source, twiddle, first
                )
                mixed_axis(axis_bits, inner_bits, self._mixed_axis_cols, False)(
                    first, twiddle, second
                )
                return second
            if self._shared_axis:
                _square_axis_fft(self.n, self.real_dtype, True)(source, twiddle, first)
                _square_axis_fft(self.n, self.real_dtype, False)(first, twiddle, second)
                return second
            _initial_tile_fft(self.n, self.real_dtype)(source, twiddle, first)
            length = 512
            while length <= self.n:
                if length <= self.n // 8:
                    _butterfly_fused(self.n, self.real_dtype, length)(first, twiddle, second)
                    first, second = second, first
                    length *= 16
                    continue
                _butterfly(self.n, self.real_dtype, length)(first, twiddle, second)
                first, second = second, first
                length *= 2
            return first

        source = torch.view_as_real(x.resolve_conj().contiguous())
        output = transform(source.reshape(-1, self.n, 2))
        return torch.view_as_complex(output.reshape(*x.shape, 2))
