"""MUSA block-scaled FP8 quantization with one register-resident tile per CTA."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import FP8_E4M3_MAX, QUANT_SCALE_BLOCK
from tileops._kernels.quantization.fp8_quant_per_block import FP8QuantPerBlockUnalignedFwdKernel
from tileops._kernels.quantization.int8_codes import SMALL_SCALE


@functools.lru_cache(maxsize=32)
def fp8_quant_per_block(rows: int, cols: int, dtype: str, threads: int, refine: bool):
    """Refine a reciprocal quotient while its residual can affect the FP8 code.

    The two fused operations follow the shared FP8 block kernel, including the
    sign of a zero quotient. NaN, infinity and tiny scales use the original
    divide and clamp. The published scale always uses the original IEEE divide.
    """
    block = QUANT_SCALE_BLOCK
    col_blocks = -(-cols // block)

    @tilelang.jit(out_idx=[], target="musa")
    def build():
        @T.macro
        def store(q, values, scales, bx, by, use_reciprocal: bool):
            if use_reciprocal:
                reciprocal = T.ieee_frcp(scales[0])
            for index in T.Parallel(block * block):
                row = by * block + index // block
                col = bx * block + index % block
                if (row < rows) & (col < cols):
                    value = values[index]
                    if use_reciprocal:
                        initial = value * reciprocal
                        residual = T.ieee_fmaf(initial, scales[0], -value)
                        code = T.ieee_fmaf(-residual, reciprocal, initial)
                    else:
                        quotient = T.ieee_fdiv(value, scales[0])
                        code = T.if_then_else(
                            T.isnan(quotient),
                            quotient,
                            T.clamp(quotient, T.float32(-FP8_E4M3_MAX), T.float32(FP8_E4M3_MAX)),
                        )
                    q[row * cols + col] = T.cast(code, "float8_e4m3fn")

        @T.prim_func
        def main(
            x: T.Tensor((rows * cols,), dtype),
            q: T.Tensor((rows * cols,), "float8_e4m3fn"),
            scale: T.Tensor((-(-rows // block) * col_blocks,), "float32"),
        ):
            with T.Kernel(col_blocks, T.ceildiv(rows, block), threads=threads) as (bx, by):
                values = T.alloc_fragment((block * block,), "float32")
                bits = T.alloc_fragment((block * block,), "int32")
                maximum = T.alloc_fragment((1,), "int32")
                scales = T.alloc_fragment((1,), "float32")
                for index in T.Parallel(block * block):
                    row = by * block + index // block
                    col = bx * block + index % block
                    values[index] = T.if_then_else(
                        (row < rows) & (col < cols),
                        T.cast(x[row * cols + col], "float32"),
                        T.float32(0),
                    )
                    bits[index] = T.reinterpret(T.abs(values[index]), "int32")
                T.reduce_max(bits, maximum, dim=0)
                amax = T.reinterpret(maximum[0], "float32")
                scales[0] = T.if_then_else(
                    amax > 0, T.ieee_fdiv(amax, T.float32(FP8_E4M3_MAX)), T.float32(1)
                )
                scale[by * col_blocks + bx] = scales[0]
                if refine:
                    if (maximum[0] < T.int32(0x7F800000)) & (scales[0] >= T.float32(SMALL_SCALE)):
                        store(q, values, scales, bx, by, True)
                    else:
                        store(q, values, scales, bx, by, False)
                else:
                    store(q, values, scales, bx, by, False)

        return main

    return build()


class MusaFP8QuantPerBlockFwdKernel(FP8QuantPerBlockUnalignedFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @property
    def default_config(self):
        threads = 512 if self.build_target.arch == 31 else 256
        return {"threads": threads, "min_blocks": None, "evict_first": False}

    def _compile(self, cfg):
        if cfg["min_blocks"] is not None or cfg["evict_first"]:
            raise ValueError(
                "MUSA FP8 block quantization does not support min_blocks or evict_first"
            )
        return fp8_quant_per_block(
            self.call.rows,
            self.call.cols,
            self.dtype_str,
            cfg["threads"],
            self.build_target.arch == 31,
        )
