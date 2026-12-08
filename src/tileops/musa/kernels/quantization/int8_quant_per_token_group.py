"""Warp-local INT8 token-group quantization on MP31."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import QUANT_SCALE_BLOCK, VECTOR_ACCESS_BYTES
from tileops._kernels.quantization.int8_codes import SCALE_UP, SMALL_SCALE, abs_bits, quantize
from tileops._kernels.quantization.int8_quant_per_block import INT8QuantPerBlockShiftedFwdKernel


@tilelang.jit(target="musa", out_idx=[])
def _grouped_quantize(rows, cols, dtype, aligned):
    lanes = 16
    groups_per_cta = 8
    items = QUANT_SCALE_BLOCK // lanes
    item_bytes = 4 if dtype == "float32" else 2
    vector = min(items, VECTOR_ACCESS_BYTES // item_bytes)
    if not aligned or cols % vector:
        vector = 1
    row_groups = T.ceildiv(cols, QUANT_SCALE_BLOCK)
    groups = rows * row_groups
    infinity_bits = 0x7F800000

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
            if cols % QUANT_SCALE_BLOCK == 0:
                column = lane * items
                base = group * QUANT_SCALE_BLOCK + column
            else:
                column = group % row_groups * QUANT_SCALE_BLOCK + lane * items
                base = group // row_groups * cols + column
            held = T.alloc_local((items,), dtype)
            result = T.alloc_local((items,), "int8")
            maximum = T.alloc_var("int32", 0)
            for chunk in T.unroll(items // vector):
                for item in T.vectorized(vector):
                    offset = chunk * vector + item
                    held[offset] = T.if_then_else(
                        (group < groups)
                        & ((cols % QUANT_SCALE_BLOCK == 0) | (column + chunk * vector < cols)),
                        source[base + offset],
                        T.cast(0, dtype),
                    )
            for item in T.unroll(items):
                maximum = T.max(maximum, abs_bits(T.cast(held[item], "float32")))
            for stage in T.unroll(4):
                maximum = T.max(maximum, T.shfl_xor(maximum, 1 << stage))
            if group < groups:
                if maximum < infinity_bits and maximum > 0:
                    magnitude = T.reinterpret(maximum, "float32")
                    scale = T.alloc_var("float32", T.ieee_fdiv(magnitude, T.float32(127)))
                    if lane == 0:
                        scales[group] = scale
                    if scale != 0:
                        factor = T.alloc_var(
                            "float32",
                            T.if_then_else(
                                scale < T.float32(SMALL_SCALE), T.float32(SCALE_UP), T.float32(1)
                            ),
                        )
                        divisor = T.alloc_var("float32", scale * factor)
                        reciprocal = T.alloc_var("float32", T.ieee_frcp(divisor))
                        for item in T.unroll(items):
                            value = T.cast(held[item], "float32") * factor
                            result[item] = quantize(value, divisor, reciprocal, True)
                    else:
                        for item in T.unroll(items):
                            bits = T.reinterpret(T.cast(held[item], "float32"), "int32")
                            result[item] = T.if_then_else(
                                (bits & 0x7FFFFFFF) == 0,
                                T.int8(0),
                                T.if_then_else(bits < 0, T.int8(-127), T.int8(127)),
                            )
                else:
                    if lane == 0:
                        scales[group] = T.if_then_else(
                            maximum == infinity_bits, T.infinity("float32"), T.float32(1)
                        )
                    for item in T.unroll(items):
                        value = T.cast(held[item], "float32")
                        rounded = T.clamp(value, T.float32(-127), T.float32(127))
                        result[item] = T.if_then_else(
                            (maximum > infinity_bits) & ~T.isnan(value),
                            T.cast(T.reinterpret(rounded + T.float32(12582912), "int32"), "int8"),
                            T.int8(0),
                        )
                for chunk in T.unroll(items // vector):
                    if (cols % QUANT_SCALE_BLOCK == 0) | (column + chunk * vector < cols):
                        for item in T.vectorized(vector):
                            offset = chunk * vector + item
                            codes[base + offset] = result[offset]

    return main


class MusaINT8QuantPerTokenGroupFwdKernel(INT8QuantPerBlockShiftedFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31]
    general = False
    preferred_over = frozenset({"int8_quant_per_block_shifted_fwd_musa"})

    @property
    def autotune_configs(self):
        return None

    def _compile(self, cfg, aligned):
        return _grouped_quantize.compile(self.call.rows, self.call.cols, self.dtype_str, aligned)

    def forward(self, x):
        self._require_devices(x=x)
        codes = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        scales = torch.empty(
            (self.call.rows, -(-self.call.cols // QUANT_SCALE_BLOCK)),
            dtype=torch.float32,
            device=x.device,
        )
        if x.numel():
            aligned = x.data_ptr() % VECTOR_ACCESS_BYTES == 0
            self.program(self._compile, aligned)(x.view(-1), codes.view(-1), scales.view(-1))
        return codes, scales
