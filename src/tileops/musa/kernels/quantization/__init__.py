import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import (
    QUANT_SCALE_BLOCK,
    VECTOR_ACCESS_BYTES,
)
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.quantization.fp4_quant import FP4QuantKernel
from tileops._kernels.quantization.int4_quant_per_group import INT4QuantPerGroupRowFwdKernel
from tileops._kernels.quantization.int8_codes import SCALE_UP, SMALL_SCALE, quantize
from tileops._kernels.quantization.int8_dequant import (
    INT8DequantPerBlockFwdKernel,
    INT8DequantPerChannelFwdKernel,
    INT8DequantPerTensorFwdKernel,
    INT8DequantPerTensorSmallFwdKernel,
    _int8_dequant_per_channel_kernel,
    _int8_dequant_per_tensor_kernel,
)
from tileops._kernels.quantization.int8_quant_per_block import INT8QuantPerBlockShiftedFwdKernel
from tileops._kernels.quantization.int8_quant_per_channel import (
    INT8QuantPerChannelFwdKernel,
    SmoothQuantFwdKernel,
)
from tileops._kernels.quantization.int8_quant_per_tensor import INT8QuantPerTensorFwdKernel
from tileops.musa.kernels.constants import SM_RESIDENT_BLOCKS
from tileops.musa.kernels.quantization.fp8_quant import MusaFP8QuantKernel
from tileops.musa.kernels.quantization.fp8_quant_per_block import MusaFP8QuantPerBlockFwdKernel
from tileops.musa.kernels.quantization.int4_register_pack import (
    int4_quant_register_pack,
    register_pack_threads,
)
from tileops.musa.kernels.quantization.int8_dequant import (
    compile_dequant_fp16,
    dequant_per_block_ragged_fp32,
    dequant_per_tensor_direct,
)
from tileops.musa.kernels.quantization.int8_quant_per_channel import int8_quant_per_channel
from tileops.musa.kernels.quantization.int8_quant_per_token_group import (
    MusaINT8QuantPerTokenGroupFwdKernel,
)
from tileops.musa.kernels.quantization.smooth_quant import smooth_quant_rows


@T.macro
def _quantize_int8_musa(value, scale):
    small = (scale > 0) & (scale < T.float32(SMALL_SCALE))
    factor = T.if_then_else(small, T.float32(SCALE_UP), T.float32(1))
    scaled = T.if_then_else(scale > 0, scale * factor, T.float32(1))
    rcp = T.ieee_frcp(scaled)
    precise = quantize(value * factor, scaled, rcp, True)
    normal = T.cast(
        T.reinterpret(
            T.clamp(T.ieee_fdiv(value, scale), T.float32(-127), T.float32(127))
            + T.float32(12582912),
            "int32",
        ),
        "int8",
    )
    code = T.if_then_else(small, precise, normal)
    return T.if_then_else(
        scale == 0,
        T.if_then_else(value > 0, T.int8(127), T.if_then_else(value < 0, T.int8(-127), T.int8(0))),
        code,
    )


@T.macro
def _quantize_int8_precise(value, scale):
    small = (scale > 0) & (scale < T.float32(SMALL_SCALE))
    factor = T.if_then_else(small, T.float32(SCALE_UP), T.float32(1))
    scaled = T.if_then_else(scale > 0, scale * factor, T.float32(1))
    rcp = T.ieee_frcp(scaled)
    precise = quantize(value * factor, scaled, rcp, True)
    normal = T.cast(
        T.reinterpret(
            T.clamp(T.ieee_fdiv(value, scale), T.float32(-127), T.float32(127))
            + T.float32(12582912),
            "int32",
        ),
        "int8",
    )
    code = T.if_then_else(small, precise, normal)
    return T.if_then_else(
        scale == 0,
        T.if_then_else(value > 0, T.int8(127), T.if_then_else(value < 0, T.int8(-127), T.int8(0))),
        code,
    )


class MusaFP4QuantKernel(FP4QuantKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]


_CHANNEL_BF16_THREADS = 256
_CHANNEL_BF16_VECTOR = 4
_CHANNEL_BF16_TILE = _CHANNEL_BF16_THREADS * _CHANNEL_BF16_VECTOR
_CHANNEL_BF16_STREAM_BYTES = 512 << 20


@tilelang.jit(out_idx=[2], target="musa")
def _musa_dequant_per_channel_bf16_stream(rows, cols):
    tile = _CHANNEL_BF16_TILE
    width = _CHANNEL_BF16_VECTOR
    tiles_per_row = cols // tile

    @T.prim_func
    def main(
        codes: T.Tensor((rows * cols,), "int8"),
        scales: T.Tensor((rows,), "float32"),
        output: T.Tensor((rows * cols,), "bfloat16"),
    ):
        with T.Kernel(rows * tiles_per_row, threads=_CHANNEL_BF16_THREADS) as block:
            thread = T.get_thread_binding()
            base = block * tile + thread * width
            held = T.alloc_local((width,), "int8")
            values = T.alloc_local((width,), "bfloat16")
            for item in T.vectorized(width):
                held[item] = codes[base + item]
            factor = scales[block // tiles_per_row]
            for item in T.unroll(width):
                values[item] = T.Cast("bfloat16", T.Cast("float32", held[item]) * factor)
            for item in T.vectorized(width):
                output[base + item] = values[item]

    return main


class MusaINT8DequantPerChannelFwdKernel(INT8DequantPerChannelFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def _uses_narrow_rows(self):
        return (
            self.dtype == torch.bfloat16
            and self.call.m * self.call.k < (1 << 17)
            and self.call.k % (VECTOR_ACCESS_BYTES // self.dtype.itemsize) != 0
        )

    @property
    def default_config(self):
        if self._uses_narrow_rows():
            return {"threads": 256, "steps": 1}
        return super().default_config

    def _compile(self, cfg):
        if self.dtype == torch.float16:
            return compile_dequant_fp16(self.kernel, cfg["threads"], cfg["steps"])
        if self._uses_narrow_rows() and cfg == self.default_config:
            kernel = _int8_dequant_per_channel_kernel(self.call.m, self.call.k, self.dtype_str, 2)
            return kernel(cfg["threads"], cfg["steps"])
        return super()._compile(cfg)

    def _compile_bf16_stream(self, cfg):
        return _musa_dequant_per_channel_bf16_stream.compile(self.call.m, self.call.k)

    def forward(self, q, scale):
        if (
            self.dtype == torch.bfloat16
            and self.build_target.arch == 31
            and self.call.k % _CHANNEL_BF16_TILE == 0
            and q.numel() * (q.element_size() + self.dtype.itemsize) >= _CHANNEL_BF16_STREAM_BYTES
            and q.data_ptr() % _CHANNEL_BF16_VECTOR == 0
            and not self._tune_requested
            and self.config == self.default_config
        ):
            self._require_devices(q=q, scale=scale)
            result = self.program(self._compile_bf16_stream)(q.view(-1), scale.view(-1))
            return result.view(q.shape)
        return super().forward(q, scale)


@tilelang.jit(out_idx=[2], target="musa")
def _dequant_ragged_fp16(elements: int, threads: int):
    width = VECTOR_ACCESS_BYTES // 2
    tile = threads * width
    full, tail = divmod(elements, tile)

    @T.macro
    def convert(code, factor):
        return T.Cast("float16", T.Cast("float32", code) * factor)

    @T.prim_func
    def main(
        q: T.Tensor((elements,), "int8"),
        scale: T.Tensor((1,), "float32"),
        out: T.Tensor((elements,), "float16"),
    ):
        with T.Kernel(full + 1, threads=threads) as block:
            factor = scale[0]
            if block < full:
                lane = T.get_thread_binding()
                base = block * tile + lane * width
                codes = T.alloc_local((width,), "int8")
                values = T.alloc_local((width,), "float16")
                for item in T.vectorized(width):
                    codes[item] = q[base + item]
                for item in T.unroll(width):
                    values[item] = convert(codes[item], factor)
                for item in T.vectorized(width):
                    out[base + item] = values[item]
            else:
                for item in T.Parallel(tail):
                    index = full * tile + item
                    out[index] = convert(q[index], factor)

    return main


class MusaINT8DequantPerTensorFwdKernel(INT8DequantPerTensorFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    _DIRECT_THREADS = 128
    _DIRECT_VECTORS = 2
    _DIRECT_WIDTH = VECTOR_ACCESS_BYTES // 2

    def _stream_schedule(self, props, vec, max_tile):
        """Choose a register store tile for short BF16 sweeps and ragged FP32."""
        working_set = self.n * (1 + self.dtype.itemsize)
        if self.dtype == torch.bfloat16 and working_set <= props.L2_cache_size // 2:
            wave_elements = props.multi_processor_count * 128 * vec
            if wave_elements <= self.n <= 4 * wave_elements:
                return 256, 1, False, 2
            return (128 if self.n < wave_elements else 64), 1, False, None
        default_tile = self._THREADS * self._STEPS * vec
        if self.dtype == torch.float32 and self.n >= max_tile and self.n % default_tile:
            return 128, 2, True, vec
        return None

    def __init__(self, call, config=None):
        Kernel.__init__(self, device_index=call.device_index)
        self.call = call
        n, out_dtype, device_index = call.m * call.k, call.out_dtype, call.device_index
        self.n = n
        self.dtype = out_dtype
        vec = VECTOR_ACCESS_BYTES // out_dtype.itemsize
        props = torch.musa.get_device_properties(device_index)
        max_tile = max(self._TUNE_THREADS) * max(self._TUNE_STEPS) * vec
        self._schedule = self._stream_schedule(props, vec, max_tile)
        staged = self._STAGED and n >= max_tile if self._schedule is None else self._schedule[2]
        self.kernel = _int8_dequant_per_tensor_kernel(
            n,
            self.dtype_str,
            vec,
            staged,
            props.max_threads_per_multi_processor,
            SM_RESIDENT_BLOCKS[self.build_target.arch],
        )
        self.init_config(config)

    @property
    def default_config(self):
        if self._schedule is None:
            return super().default_config
        threads, steps, _, _ = self._schedule
        return {"threads": threads, "steps": steps}

    @property
    def autotune_configs(self):
        if self._schedule is not None:
            return [self.default_config]
        return super().autotune_configs

    def forward(self, q, scale):
        target = self.build_target
        tile = self._DIRECT_THREADS * self._DIRECT_VECTORS * self._DIRECT_WIDTH
        if (
            target.arch == 31
            and self.dtype in (torch.float16, torch.bfloat16)
            and self.n >= 2 * target.sm_count * tile
            and q.data_ptr() % self._DIRECT_WIDTH == 0
            and not self._tune_requested
            and self.config == self.default_config
        ):
            self._require_devices(q=q, scale=scale)
            output = self.program(self._compile_direct)(q.view(-1), scale.view(-1))
            return output.view(q.shape)
        return super().forward(q, scale)

    def _compile_direct(self, _cfg):
        args = (
            self.n,
            self.dtype_str,
            self._DIRECT_THREADS,
            self._DIRECT_VECTORS,
            self._DIRECT_WIDTH,
        )
        if self.dtype == torch.float16:
            return compile_dequant_fp16(dequant_per_tensor_direct, *args)
        return dequant_per_tensor_direct.compile(*args)

    def _compile(self, cfg):
        if self._schedule is not None and cfg == self.default_config:
            threads, steps, _, width = self._schedule
            if width is not None:
                return dequant_per_tensor_direct.compile(
                    self.n, self.dtype_str, threads, steps, width
                )
        threads = 128
        tile = threads * (VECTOR_ACCESS_BYTES // 2)
        if (
            self.dtype == torch.float16
            and tile <= self.n < INT8DequantPerTensorSmallFwdKernel._MAX_CODES
            and self.n % tile
            and cfg == self.default_config
        ):
            return compile_dequant_fp16(_dequant_ragged_fp16, self.n, threads)
        if self.dtype == torch.float16:
            return compile_dequant_fp16(self.kernel, cfg["threads"], cfg["steps"])
        return super()._compile(cfg)


@functools.lru_cache(maxsize=32)
def _musa_dequant_per_block(m, k, dtype):
    n = m * k
    scale_cols = (k + 127) // 128

    @tilelang.jit(out_idx=[2])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((n,), "int8"),
            scale: T.Tensor((m * scale_cols,), "float32"),
            out: T.Tensor((n,), dtype),
        ):
            with T.Kernel(T.ceildiv(n, 256), threads=128) as block:
                for offset in T.Parallel(256):
                    index = block * 256 + offset
                    if index < n:
                        out[index] = T.Cast(
                            dtype,
                            T.Cast("float32", q[index])
                            * scale[(index // k) * scale_cols + (index % k) // 128],
                        )

        return main

    if dtype == "float16":
        return compile_dequant_fp16(build)
    return build()


@tilelang.jit(out_idx=[2], target="musa")
def _musa_dequant_per_block_vector(rows, cols, dtype, width):
    elements = rows * cols
    aligned = cols % QUANT_SCALE_BLOCK == 0
    scale_cols = -(-cols // QUANT_SCALE_BLOCK)
    row_packets = cols // width
    group_packets = QUANT_SCALE_BLOCK // width
    packets = rows * row_packets
    threads = 128 if aligned else 64

    @T.prim_func
    def main(
        q: T.Tensor((elements,), "int8"),
        scale: T.Tensor((rows * scale_cols,), "float32"),
        out: T.Tensor((elements,), dtype),
    ):
        with T.Kernel(T.ceildiv(packets, threads), threads=threads) as block:
            packet = block * threads + T.get_thread_binding()
            if packets % threads == 0 or packet < packets:
                if aligned:
                    scale_idx = packet // group_packets
                else:
                    scale_idx = (packet // row_packets) * scale_cols + (
                        packet % row_packets
                    ) // group_packets
                factor = scale[scale_idx]
                codes = T.alloc_local((width,), "int8")
                values = T.alloc_local((width,), dtype)
                for item in T.vectorized(width):
                    codes[item] = q[packet * width + item]
                for item in T.unroll(width):
                    values[item] = T.Cast(dtype, T.Cast("float32", codes[item]) * factor)
                for item in T.vectorized(width):
                    out[packet * width + item] = values[item]

    return main


class MusaINT8DequantPerBlockFwdKernel(INT8DequantPerBlockFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(self, call, config=None):
        Kernel.__init__(self, device_index=call.device_index)
        self.call = call
        m, k, out_dtype = call.m, call.k, call.out_dtype
        self.m = m
        self.k = k
        self.dtype = out_dtype
        self.init_config(config)

    def forward(self, q, scale):
        width = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        if q.data_ptr() % width != 0 or (self.k % width != 0 and self.dtype != torch.float32):
            return super().forward(q, scale)
        self._require_devices(q=q, scale=scale)
        out = self.program(self._compile, width)(q.view(-1), scale.view(-1))
        return out.view(q.shape)

    def _compile(self, cfg, width=0):
        if width:
            if self.k % width:
                return dequant_per_block_ragged_fp32.compile(self.m, self.k)
            if self.dtype == torch.float16:
                return compile_dequant_fp16(
                    _musa_dequant_per_block_vector, self.m, self.k, self.dtype_str, width
                )
            return _musa_dequant_per_block_vector.compile(self.m, self.k, self.dtype_str, width)
        return _musa_dequant_per_block(self.m, self.k, self.dtype_str)


REGISTRY = {
    "FP4QuantPerGroupFwdOp": {"fp4_quant": MusaFP4QuantKernel},
    "FP8QuantPerTokenGroupFwdOp": {"fp8_quant_kernel": MusaFP8QuantKernel},
    "INT8DequantPerChannelFwdOp": {"int8_dequant_per_channel": MusaINT8DequantPerChannelFwdKernel},
    "INT8DequantPerTensorFwdOp": {"int8_dequant_per_tensor": MusaINT8DequantPerTensorFwdKernel},
    "INT8DequantPerBlockFwdOp": {"int8_dequant_per_block": MusaINT8DequantPerBlockFwdKernel},
}


@functools.lru_cache(maxsize=32)
def _musa_int8_quant_per_block(rows, cols, dtype):
    blocks = (cols + 127) // 128

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((rows, cols), dtype),
            q: T.Tensor((rows, cols), "int8"),
            scale: T.Tensor((rows, blocks), "float32"),
        ):
            with T.Kernel(blocks, rows, threads=128) as (block, row):
                values = T.alloc_fragment((128,), "float32")
                maximum = T.alloc_fragment((1,), "float32")
                scales = T.alloc_fragment((1,), "float32")
                for offset in T.Parallel(128):
                    column = block * 128 + offset
                    values[offset] = T.if_then_else(
                        column < cols, T.Cast("float32", x[row, column]), T.float32(0)
                    )
                T.reduce_absmax(values, maximum, dim=0)
                scales[0] = T.if_then_else(
                    maximum[0] > 0, T.ieee_fdiv(maximum[0], T.float32(127)), T.float32(1)
                )
                scale[row, block] = scales[0]
                for offset in T.Parallel(128):
                    column = block * 128 + offset
                    if column < cols:
                        q[row, column] = _quantize_int8_precise(values[offset], scales[0])

        return main

    return build()


@tilelang.jit(out_idx=[], target="musa")
def _musa_int8_quant_per_block_halfwarp(groups):
    lanes = 16
    groups_per_cta = 8
    items = 128 // lanes
    infinity_bits = 0x7F800000

    @T.prim_func
    def main(
        source: T.Tensor((groups, 128), "float32"),
        codes: T.Tensor((groups, 128), "int8"),
        scales: T.Tensor((groups, 1), "float32"),
    ):
        with T.Kernel(T.ceildiv(groups, groups_per_cta), threads=lanes * groups_per_cta) as tile:
            thread = T.get_thread_binding()
            lane = thread % lanes
            group = tile * groups_per_cta + thread // lanes
            held = T.alloc_local((items,), "float32")
            result = T.alloc_local((items,), "int8")
            magnitude = T.alloc_var("int32", 0)
            if group < groups:
                for item in T.vectorized(items):
                    held[item] = source[group, lane * items + item]
                for item in T.unroll(items):
                    abs_bits = T.reinterpret(held[item], "int32") & 0x7FFFFFFF
                    magnitude = T.max(magnitude, T.Select(abs_bits <= infinity_bits, abs_bits, 0))
            for stage in T.unroll(4):
                magnitude = T.max(magnitude, T.shfl_xor(magnitude, 1 << stage))
            if group < groups:
                maximum = T.reinterpret(magnitude, "float32")
                scale = T.alloc_var(
                    "float32",
                    T.if_then_else(maximum > 0, T.ieee_fdiv(maximum, T.float32(127)), T.float32(1)),
                )
                if lane == 0:
                    scales[group, 0] = scale
                for item in T.unroll(items):
                    result[item] = _quantize_int8_precise(held[item], scale)
                for item in T.vectorized(items):
                    codes[group, lane * items + item] = result[item]

    return main


@tilelang.jit(out_idx=[], target="musa")
def _musa_int8_quant_per_block_grouped16(rows, cols, dtype):
    width = QUANT_SCALE_BLOCK
    lanes = 16
    groups_per_cta = 8
    items = width // lanes
    vector = min(items, VECTOR_ACCESS_BYTES // 2)
    if cols % vector:
        vector = 1
    row_groups = (cols + width - 1) // width
    groups = rows * row_groups

    @T.prim_func
    def main(
        source: T.Tensor((rows * cols,), dtype),
        codes: T.Tensor((rows * cols,), "int8"),
        scales: T.Tensor((groups,), "float32"),
    ):
        with T.Kernel(T.ceildiv(groups, groups_per_cta), threads=lanes * groups_per_cta) as tile:
            thread = T.get_thread_binding()
            lane = thread % lanes
            group = tile * groups_per_cta + thread // lanes
            if cols % width == 0:
                base = group * width + lane * items
                column = lane * items
            else:
                column = group % row_groups * width + lane * items
                base = group // row_groups * cols + column
            held = T.alloc_local((items,), dtype)
            result = T.alloc_local((items,), "int8")
            maximum = T.alloc_var("int32", 0)
            for chunk in T.unroll(items // vector):
                for item in T.vectorized(vector):
                    offset = chunk * vector + item
                    held[offset] = T.if_then_else(
                        (group < groups) & ((cols % width == 0) | (column + chunk * vector < cols)),
                        source[base + offset],
                        T.cast(0, dtype),
                    )
            for item in T.unroll(items):
                value = T.cast(held[item], "float32")
                bits = T.reinterpret(value, "int32") & 0x7FFFFFFF
                maximum = T.max(maximum, T.Select(bits <= 0x7F800000, bits, 0))
            for stage in T.unroll(4):
                maximum = T.max(maximum, T.shfl_xor(maximum, 1 << stage))
            if group < groups:
                magnitude = T.reinterpret(maximum, "float32")
                scale = T.alloc_var(
                    "float32",
                    T.if_then_else(
                        magnitude > 0, T.ieee_fdiv(magnitude, T.float32(127)), T.float32(1)
                    ),
                )
                if lane == 0:
                    scales[group] = scale
                for item in T.unroll(items):
                    result[item] = _quantize_int8_precise(T.cast(held[item], "float32"), scale)
                for chunk in T.unroll(items // vector):
                    if (cols % width == 0) | (column + chunk * vector < cols):
                        for item in T.vectorized(vector):
                            offset = chunk * vector + item
                            codes[base + offset] = result[offset]

    return main


class MusaINT8QuantPerBlockKernel(INT8QuantPerBlockShiftedFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @property
    def autotune_configs(self):
        return None

    def _compile(self, cfg):
        return _musa_int8_quant_per_block(self.call.rows, self.call.cols, self.dtype_str)

    def _compile_halfwarp(self, cfg):
        return _musa_int8_quant_per_block_halfwarp.compile(self.call.rows * (self.call.cols // 128))

    def _compile_grouped16(self, cfg):
        return _musa_int8_quant_per_block_grouped16.compile(
            self.call.rows, self.call.cols, self.dtype_str
        )

    def forward(self, x):
        self._require_devices(x=x)
        q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        scale = torch.empty(
            (self.call.rows, -(-self.call.cols // 128)), dtype=torch.float32, device=x.device
        )
        if (
            self.build_target.arch == 31
            and self.dtype == torch.float32
            and self.call.cols % 128 == 0
            and 0 < x.numel() <= 2**31 - 1
            and x.data_ptr() % 16 == 0
        ):
            self.program(self._compile_halfwarp)(
                x.view(-1, 128), q.view(-1, 128), scale.view(-1, 1)
            )
        elif (
            self.build_target.arch == 31
            and self.dtype in (torch.float16, torch.bfloat16)
            and 0 < x.numel() <= 2**31 - 1
            and x.data_ptr() % 16 == 0
        ):
            self.program(self._compile_grouped16)(x.view(-1), q.view(-1), scale.view(-1))
        else:
            self.program(self._compile)(x, q, scale)
        return q, scale


REGISTRY["INT8QuantPerTokenGroupFwdOp"] = {
    "musa_int8_quant_per_token_group": MusaINT8QuantPerTokenGroupFwdKernel,
    "int8_quant_per_block_shifted_fwd": MusaINT8QuantPerBlockKernel,
}


@functools.lru_cache(maxsize=32)
def _musa_int4_quant_per_group(rows, cols, group_size):
    groups = rows * cols // group_size
    width = max(128, 1 << (group_size - 1).bit_length())

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            w: T.Tensor((rows * cols,), "float16"),
            packed: T.Tensor((rows * cols // 2,), "int8"),
            params: T.Tensor((groups, 2), "float32"),
        ):
            with T.Kernel(groups, threads=128) as group:
                values = T.alloc_fragment((width,), "float32")
                lows = T.alloc_fragment((width,), "float32")
                highs = T.alloc_fragment((width,), "float32")
                low = T.alloc_fragment((1,), "float32")
                high = T.alloc_fragment((1,), "float32")
                multiplier = T.alloc_fragment((1,), "float32")
                offset = T.alloc_fragment((1,), "float32")
                codes = T.alloc_shared((width,), "int32")
                for index in T.Parallel(width):
                    values[index] = T.if_then_else(
                        index < group_size,
                        T.Cast("float32", w[group * group_size + index]),
                        T.float32(0),
                    )
                    lows[index] = T.if_then_else(
                        index < group_size, values[index], T.float32(65504)
                    )
                    highs[index] = T.if_then_else(
                        index < group_size, values[index], T.float32(-65504)
                    )
                T.reduce_min(lows, low, dim=0)
                T.reduce_max(highs, high, dim=0)
                multiplier[0] = T.if_then_else(
                    high[0] == low[0], T.float32(1), T.ieee_fdiv(T.float32(16), high[0] - low[0])
                )
                offset[0] = (high[0] + low[0]) * T.float32(0.5)
                params[group, 0] = T.ieee_fdiv(T.float32(1), multiplier[0])
                params[group, 1] = offset[0]
                for index in T.Parallel(width):
                    codes[index] = T.Cast(
                        "int32",
                        T.clamp(
                            T.nearbyint((values[index] - offset[0]) * multiplier[0]),
                            T.float32(-8),
                            T.float32(7),
                        ),
                    )
                T.sync_threads()
                for index in T.Parallel(width // 2):
                    if index < group_size // 2:
                        packed[group * group_size // 2 + index] = T.Cast(
                            "int8", (codes[index * 2] << 4) | (codes[index * 2 + 1] & 15)
                        )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _musa_int4_quant_subgroups(rows, cols, group_size):
    total = rows * cols
    groups = total // group_size
    threads, elements_per_lane = 128, 8
    lanes_per_group = group_size // elements_per_lane
    groups_per_cta = threads // lanes_per_group
    shuffle_steps = lanes_per_group.bit_length() - 1

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            w: T.Tensor((total,), "float16"),
            packed: T.Tensor((total // elements_per_lane,), "uint32"),
            params: T.Tensor((groups, 2), "float32"),
        ):
            with T.Kernel(T.ceildiv(groups, groups_per_cta), threads=threads) as block:
                lane = T.get_thread_binding()
                chunk = block * threads + lane
                group = chunk // lanes_per_group
                values = T.alloc_local((elements_per_lane,), "float16")
                low = T.alloc_var("float32", T.float32(65504))
                high = T.alloc_var("float32", T.float32(-65504))
                if group < groups:
                    for index in T.vectorized(elements_per_lane):
                        values[index] = w[chunk * elements_per_lane + index]
                    for index in T.unroll(elements_per_lane):
                        value = T.cast(values[index], "float32")
                        low = T.min(low, value)
                        high = T.max(high, value)
                for step in T.unroll(shuffle_steps):
                    distance = T.int32(lanes_per_group // 2) >> step
                    low = T.min(low, T.shfl_xor(low, distance, width=32))
                    high = T.max(high, T.shfl_xor(high, distance, width=32))
                if group < groups:
                    multiplier = T.if_then_else(
                        high == low, T.float32(1), T.ieee_fdiv(T.float32(16), high - low)
                    )
                    offset = (high + low) * 0.5
                    if lane % lanes_per_group == 0:
                        params[group, 0] = T.ieee_fdiv(T.float32(1), multiplier)
                        params[group, 1] = offset
                    word = T.alloc_var("uint32", T.uint32(0))
                    for index in T.unroll(elements_per_lane):
                        value = T.cast(values[index], "float32")
                        code = T.cast(
                            T.clamp(T.nearbyint((value - offset) * multiplier), -8.0, 7.0),
                            "int32",
                        )
                        word = word | (T.cast(code & 15, "uint32") << ((index ^ 1) * 4))
                    packed[chunk] = word

        return main

    return build()


class MusaINT4QuantKernel(INT4QuantPerGroupRowFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        reason = Kernel.refusal.__func__(cls, call)
        if reason is None and call.rows * call.cols > 2**31 - 1:
            return f"indexes elements with int32, and N * K = {call.rows * call.cols}"
        return reason

    def __init__(self, call, config=None):
        Kernel.__init__(self, device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.register_pack_threads = register_pack_threads(call.group_size)
        self.init_config(config)

    @property
    def default_config(self):
        return {}

    @property
    def autotune_configs(self):
        return None

    @property
    def use_subgroups(self):
        return self.call.group_size <= 32 * 8

    def _compile(self, cfg, pack_threads=0):
        if pack_threads:
            return int4_quant_register_pack(
                self.call.rows, self.call.cols, self.call.group_size, pack_threads
            )
        kernel = _musa_int4_quant_subgroups if self.use_subgroups else _musa_int4_quant_per_group
        return kernel(self.call.rows, self.call.cols, self.call.group_size)

    def forward(self, w):
        self._require_devices(w=w)
        rows, cols, group_size = self.call.rows, self.call.cols, self.call.group_size
        packed = torch.empty((rows, cols // 2), dtype=torch.int8, device=w.device)
        params = torch.empty((rows * cols // group_size, 2), dtype=torch.float32, device=w.device)
        output = packed.view(-1)
        pack_threads = (
            self.register_pack_threads
            if self.register_pack_threads and w.data_ptr() % VECTOR_ACCESS_BYTES == 0
            else 0
        )
        if self.use_subgroups or pack_threads:
            output = output.view(torch.uint32)
        self.program(self._compile, pack_threads)(w.view(-1), output, params)
        return packed, params


REGISTRY["INT4QuantPerGroupFwdOp"] = {"int4_quant_per_group_row_fwd": MusaINT4QuantKernel}


REGISTRY["FP8QuantPerBlockFwdOp"] = {
    "fp8_quant_per_block_unaligned_fwd": MusaFP8QuantPerBlockFwdKernel,
}


class MusaINT8QuantPerChannelFwdKernel(INT8QuantPerChannelFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(self, call, config=None):
        Kernel.__init__(self, device_index=call.device.index if call.device is not None else None)
        self.dtype = call.dtype
        self.rows = call.rows
        self.cols = call.cols
        self.init_config(config)

    @property
    def default_config(self):
        return {}

    @property
    def autotune_configs(self):
        return None

    def _compile(self, cfg):
        return int8_quant_per_channel(self.rows, self.cols, self.dtype_str)

    def forward(self, x):
        self._require_devices(x=x)
        q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        scale = torch.empty((self.rows,), dtype=torch.float32, device=x.device)
        if self.rows:
            self.program(self._compile)(x, q, scale)
        return q, scale


REGISTRY["INT8QuantPerChannelFwdOp"] = {
    "int8_quant_per_channel_fwd": MusaINT8QuantPerChannelFwdKernel,
}


@functools.lru_cache(maxsize=32)
def _musa_smooth_quant(rows, cols, dtype):
    width = max(128, 1 << (cols - 1).bit_length())

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((rows, cols), dtype),
            smooth: T.Tensor((cols,), "float32"),
            q: T.Tensor((rows, cols), "int8"),
            scale: T.Tensor((rows,), "float32"),
        ):
            with T.Kernel(rows, threads=128) as row:
                values = T.alloc_fragment((width,), "float32")
                maximum = T.alloc_fragment((1,), "float32")
                scales = T.alloc_fragment((1,), "float32")
                for col in T.Parallel(width):
                    values[col] = T.if_then_else(
                        col < cols,
                        T.ieee_fdiv(T.Cast("float32", x[row, col]), smooth[col]),
                        T.float32(0),
                    )
                T.reduce_absmax(values, maximum, dim=0)
                scales[0] = T.if_then_else(
                    maximum[0] > 0, T.ieee_fdiv(maximum[0], T.float32(127)), T.float32(1)
                )
                scale[row] = scales[0]
                for col in T.Parallel(width):
                    if col < cols:
                        q[row, col] = _quantize_int8_musa(values[col], scales[0])

        return main

    return build()


class MusaSmoothQuantFwdKernel(SmoothQuantFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(self, call, config=None):
        Kernel.__init__(self, device_index=call.device.index if call.device is not None else None)
        self.dtype = call.dtype
        self.rows = call.rows
        self.cols = call.cols
        self.init_config(config)

    @property
    def default_config(self):
        return {}

    @property
    def autotune_configs(self):
        return None

    def _compile(self, cfg):
        if self.build_target.arch == 31:
            width = max(128, 1 << (self.cols - 1).bit_length())
            full_wave = self.rows >= self.build_target.sm_count
            threads = 128 if full_wave and width <= 128 * 32 else 512
            return smooth_quant_rows(self.rows, self.cols, self.dtype_str, threads)
        return _musa_smooth_quant(self.rows, self.cols, self.dtype_str)

    def forward(self, x, smooth):
        self._require_devices(x=x, smooth=smooth)
        q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        scale = torch.empty((self.rows,), dtype=torch.float32, device=x.device)
        if self.rows:
            self.program(self._compile)(x, smooth, q, scale)
        return q, scale


REGISTRY["SmoothQuantFwdOp"] = {"smooth_quant_fwd": MusaSmoothQuantFwdKernel}


@functools.lru_cache(maxsize=32)
def _musa_int8_per_tensor(numel, dtype):
    blocks = min(1024, -(-numel // 1024))
    tiles = -(-numel // (blocks * 1024))

    @tilelang.jit(out_idx=[])
    def partial_build():
        @T.prim_func
        def main(x: T.Tensor((numel,), dtype), partial: T.Tensor((blocks,), "int32")):
            with T.Kernel(blocks, threads=256) as block:
                maxima = T.alloc_fragment((1024,), "int32")
                result = T.alloc_fragment((1,), "int32")
                T.clear(maxima)
                for tile in T.serial(tiles):
                    for offset in T.Parallel(1024):
                        index = (tile * blocks + block) * 1024 + offset
                        if index < numel:
                            maxima[offset] = T.max(
                                maxima[offset],
                                T.reinterpret(T.abs(T.cast(x[index], "float32")), "int32"),
                            )
                T.reduce_max(maxima, result, dim=0)
                partial[block] = result[0]

        return main

    @tilelang.jit(out_idx=[])
    def scale_build():
        @T.prim_func
        def main(partial: T.Tensor((blocks,), "int32"), scale: T.Tensor((1,), "float32")):
            with T.Kernel(1, threads=256):
                values = T.alloc_fragment((1024,), "int32")
                maximum = T.alloc_fragment((1,), "int32")
                for offset in T.Parallel(1024):
                    values[offset] = T.if_then_else(offset < blocks, partial[offset], 0)
                T.reduce_max(values, maximum, dim=0)
                amax = T.reinterpret(maximum[0], "float32")
                scale[0] = T.if_then_else(amax > 0, T.ieee_fdiv(amax, T.float32(127)), T.float32(1))

        return main

    @tilelang.jit(out_idx=[])
    def output_build():
        @T.prim_func
        def main(
            x: T.Tensor((numel,), dtype),
            scale: T.Tensor((1,), "float32"),
            output: T.Tensor((numel,), "int8"),
        ):
            with T.Kernel(T.ceildiv(numel, 1024), threads=256) as block:
                multiplier = scale[0]
                if (multiplier > 0) & (multiplier < T.infinity("float32")) & (multiplier != 1):
                    factor = T.if_then_else(
                        multiplier < T.float32(SMALL_SCALE), T.float32(SCALE_UP), T.float32(1)
                    )
                    divisor = multiplier * factor
                    reciprocal = T.ieee_frcp(divisor)
                    for offset in T.Parallel(1024):
                        index = block * 1024 + offset
                        if index < numel:
                            value = T.cast(x[index], "float32") * factor
                            output[index] = quantize(value, divisor, reciprocal, True)
                else:
                    for offset in T.Parallel(1024):
                        index = block * 1024 + offset
                        if index < numel:
                            value = T.cast(x[index], "float32")
                            if multiplier == 1:
                                clamped = T.if_then_else(
                                    T.isnan(value),
                                    T.float32(0),
                                    T.clamp(value, T.float32(-127), T.float32(127)),
                                )
                                output[index] = T.cast(
                                    T.reinterpret(clamped + T.float32(12582912), "int32"), "int8"
                                )
                            elif multiplier == 0:
                                output[index] = T.if_then_else(
                                    value > 0,
                                    T.int8(127),
                                    T.if_then_else(value < 0, T.int8(-127), T.int8(0)),
                                )
                            else:
                                output[index] = T.int8(0)

        return main

    return partial_build(), scale_build(), output_build(), blocks


class MusaINT8QuantPerTensorFwdKernel(INT8QuantPerTensorFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @property
    def autotune_configs(self):
        return [self.default_config]

    def autotune(self, warmup=10, rep=20):
        self._publish(self.default_config, self._compile)

    def _compile(self, cfg):
        return _musa_int8_per_tensor(self.numel, self.dtype_str)

    def forward(self, x):
        self._require_devices(x=x)
        partial_kernel, scale_kernel, output_kernel, blocks = self.program(self._compile)
        partial = torch.empty(blocks, dtype=torch.int32, device=x.device)
        scale = torch.empty(1, dtype=torch.float32, device=x.device)
        output = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        partial_kernel(x.view(-1), partial)
        scale_kernel(partial, scale)
        output_kernel(x.view(-1), scale, output.view(-1))
        return output, scale


REGISTRY["INT8QuantPerTensorFwdOp"] = {
    "int8_quant_per_tensor_fwd": MusaINT8QuantPerTensorFwdKernel,
}
