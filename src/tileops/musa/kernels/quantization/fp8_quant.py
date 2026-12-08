"""MUSA per-token-group FP8 quantization."""

import tilelang
import tilelang.language as T
import torch
from tvm import tirx

from tileops._kernels.constants import FP8_E4M3_MAX, VECTOR_ACCESS_BYTES
from tileops._kernels.quantization.fp8_quant import FP8QuantKernel, _fp8_quant_kernel
from tileops._kernels.quantization.group_quant import (
    LAUNCH_CONFIG,
    float32_constant,
    launch_regime,
    launch_shape,
)

_MIN_FAST_EPS = 2.0**-100
_FP32_MAX = torch.finfo(torch.float32).max


@tilelang.jit(out_idx=[], target="musa")
def fp8_quant_vector_rows(width: int, dtype: str, threads: int, vector: int, eps: float):
    """Keep contiguous input values per lane and one scale per subwarp.

    Finite IEEE float values sort by magnitude when sign-cleared bits are
    compared as unsigned integers.
    Normalized values only exceed 448 by FP32 rounding error, well below
    the FP8 overflow boundary at 464, so conversion needs no explicit clamp.
    """
    lanes = width // vector
    lane_steps = lanes.bit_length() - 1
    block_rows = threads // lanes
    bits_dtype = "uint32" if dtype == "float32" else "uint16"
    magnitude_mask = 0x7FFFFFFF if dtype == "float32" else 0x7FFF
    inverse_max = float32_constant(1.0 / FP8_E4M3_MAX)
    fp8_max = T.float32(FP8_E4M3_MAX)
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        inp: T.Tensor((rows, width), dtype),
        scales: T.Tensor((rows,), "float32"),
        output: T.Tensor((rows, width), "float8_e4m3fn"),
    ):
        with T.Kernel(T.ceildiv(rows, block_rows), threads=threads) as block:
            lane = T.get_thread_binding()
            row = block * block_rows + lane // lanes
            col = lane % lanes * vector
            inputs = T.alloc_local((vector,), dtype)
            codes = T.alloc_local((vector,), "float8_e4m3fn")
            for index in T.vectorized(vector):
                inputs[index] = inp[T.min(row, rows - 1), col + index]
            magnitude = T.alloc_var("uint32")
            magnitude = T.uint32(0)
            for index in T.unroll(vector):
                bits = T.cast(T.reinterpret(inputs[index], bits_dtype), "uint32")
                magnitude = T.max(magnitude, bits & magnitude_mask)
            for step in T.unroll(lane_steps):
                magnitude = T.max(magnitude, T.shfl_xor(magnitude, lanes >> (step + 1)))
            absolute_max = T.cast(T.reinterpret(T.cast(magnitude, bits_dtype), dtype), "float32")
            peak = T.max(absolute_max, T.float32(eps))
            gain = T.float32(FP8_E4M3_MAX / 16) * T.fast_rcp(peak * T.float32(1 / 16))
            for index in T.unroll(vector):
                codes[index] = T.cast(T.cast(inputs[index], "float32") * gain, "float8_e4m3fn")
            if row < rows:
                if lane % lanes == 0:
                    initial = peak * inverse_max
                    residual = T.ieee_fmaf(-fp8_max, initial, peak)
                    scales[row] = T.ieee_fmaf(residual, inverse_max, initial)
                for index in T.vectorized(vector):
                    output[row, col + index] = codes[index]

    return main


class MusaFP8QuantKernel(FP8QuantKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def _compile(self, cfg: dict, regime: str):
        if self.use_ue8m0:
            return super()._compile(cfg, regime)
        threads, block_m = launch_shape(cfg, regime, self.group_size, self.dtype.itemsize)
        builder = _fp8_quant_kernel(
            self.group_size, self.dtype_str, threads, self.eps, self.use_ue8m0, self.e8m0
        )
        prim = builder.get_tir(block_m)
        reciprocal = float32_constant(1.0 / FP8_E4M3_MAX).value

        def exact_scale(expr):
            if isinstance(expr.b, tirx.FloatImm) and expr.b.value == reciprocal:
                return T.ieee_fdiv(expr.a, T.float32(FP8_E4M3_MAX))
            if isinstance(expr.a, tirx.FloatImm) and expr.a.value == reciprocal:
                return T.ieee_fdiv(expr.b, T.float32(FP8_E4M3_MAX))
            return expr

        body = tirx.stmt_functor.ir_transform(prim.body, None, exact_scale, ["tirx.Mul"])
        return tilelang.compile(
            prim.with_body(body),
            target="musa",
            out_idx=builder.out_idx,
            pass_configs=builder.pass_configs,
            compile_flags=builder.compile_flags,
        )

    def _compile_two_vectors(self, cfg: dict):
        return self._compile(dict(cfg, narrow_threads=128, narrow_vectors=2), "narrow")

    def _compile_vector_rows(self, cfg: dict, threads: int, vector: int):
        return fp8_quant_vector_rows.compile(
            self.group_size, self.dtype_str, threads, vector, self.eps
        )

    def forward(self, input_tensor: torch.Tensor, out_q: torch.Tensor | None):
        regime = launch_regime(input_tensor)
        itemsize = input_tensor.element_size()
        wide_vector = 2 * VECTOR_ACCESS_BYTES // itemsize
        vector = wide_vector if regime == "wide" or itemsize == 4 else wide_vector // 2
        lanes = self.group_size // vector
        aligned = input_tensor.data_ptr() % VECTOR_ACCESS_BYTES == 0 and (
            out_q is None or out_q.data_ptr() % vector == 0
        )
        default_config = self.config == LAUNCH_CONFIG
        mp31_float_scales = self.build_target.arch == 31 and not (
            self.inplace or self.use_ue8m0 or self.e8m0
        )
        power_of_two = self.group_size & (self.group_size - 1) == 0
        vector_rows = (
            mp31_float_scales
            and default_config
            and aligned
            and power_of_two
            and 1 <= lanes <= 16
            and _MIN_FAST_EPS <= self.eps <= _FP32_MAX
        )
        two_vectors = (
            mp31_float_scales
            and self.dtype == torch.float32
            and self.config["narrow_threads"] == LAUNCH_CONFIG["narrow_threads"]
            and self.config["narrow_vectors"] == LAUNCH_CONFIG["narrow_vectors"]
            and power_of_two
            and 1 <= self.group_size // wide_vector <= 16
            and regime == "narrow"
            and aligned
        )
        if not vector_rows and not two_vectors:
            return super().forward(input_tensor, out_q)
        groups = input_tensor.numel() // self.group_size
        codes = (
            torch.empty_like(input_tensor, dtype=torch.float8_e4m3fn) if out_q is None else out_q
        )
        scales = torch.empty(
            (*input_tensor.shape[:-1], self.k // self.group_size),
            dtype=self.scale_dtype,
            device=input_tensor.device,
        )
        program = (
            self.program(self._compile_vector_rows, 128, vector)
            if vector_rows
            else self.program(self._compile_two_vectors)
        )
        program(
            input_tensor.view(groups, self.group_size),
            scales.view(groups),
            codes.view(groups, self.group_size),
        )
        return codes, scales
