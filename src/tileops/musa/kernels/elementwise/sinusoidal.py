"""MUSA sinusoidal kernels."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.elementwise.sinusoidal import SinusoidalFwdKernel as _SinusoidalFwdKernel
from tileops.musa.kernels.elementwise._base import MusaKernel


@target_cache(maxsize=32)
def _make_musa_sinusoidal_kernel(seq_len, d_model, dtype):
    half = d_model // 2
    rows, cols = min(64, seq_len), min(32, half)
    width = cols * 2

    @tilelang.jit(out_idx=[0])
    def kernel(threads):
        @T.prim_func
        def main(out: T.Tensor((seq_len, d_model), dtype)):
            with T.Kernel(T.ceildiv(half, cols), T.ceildiv(seq_len, rows), threads=threads) as (
                bc,
                br,
            ):
                divisor = T.alloc_shared((cols,), "float32")
                angles = T.alloc_fragment((rows, cols), "float32")
                pe = T.alloc_fragment((rows, width), dtype)
                for col in T.Parallel(cols):
                    exponent = T.ieee_fdiv(
                        T.cast(2 * (bc * cols + col), "float32"), T.float32(d_model)
                    )
                    divisor[col] = T.pow(T.float32(10000), exponent)
                for row, col in T.Parallel(rows, cols):
                    angles[row, col] = T.ieee_fdiv(T.cast(br * rows + row, "float32"), divisor[col])
                for row, col in T.Parallel(rows, width):
                    angle = angles[row, col // 2]
                    pe[row, col] = T.cast(
                        T.if_then_else(col % 2 == 0, T.sin(angle), T.cos(angle)), dtype
                    )
                T.copy(pe, out[br * rows : (br + 1) * rows, bc * width : (bc + 1) * width])

        return main

    return kernel


@target_cache(maxsize=32)
def _make_paired_sinusoidal_kernel(seq_len, d_model, dtype):
    pairs = d_model // 2

    @tilelang.jit(out_idx=[0])
    def kernel(threads):
        @T.prim_func
        def main(out: T.Tensor((seq_len, d_model), dtype)):
            with T.Kernel(T.ceildiv(pairs, threads), seq_len, threads=threads) as (block, row):
                column = block * threads + T.get_thread_binding()
                if column < pairs:
                    exponent = T.ieee_fdiv(T.cast(2 * column, "float32"), T.float32(d_model))
                    divisor = T.pow(T.float32(10000), exponent)
                    position = T.cast(row, "float32")
                    quotient = T.call_extern("float32", "__fdividef", position, divisor)
                    remainder = T.ieee_fmaf(-quotient, divisor, position)
                    angle = T.ieee_fmaf(remainder, T.fast_rcp(divisor), quotient)
                    pair = T.alloc_local((2,), dtype)
                    pair[0] = T.cast(T.sin(angle), dtype)
                    pair[1] = T.cast(T.cos(angle), dtype)
                    for index in T.vectorized(2):
                        out[row, 2 * column + index] = pair[index]

        return main

    return kernel


class SinusoidalFwdKernel(MusaKernel, _SinusoidalFwdKernel):
    @property
    def default_config(self):
        if self._paired_output():
            return {"threads": 128}
        return super().default_config

    def _paired_output(self):
        return self.dtype in (torch.float16, torch.bfloat16)

    def _compile(self, cfg):
        builder = (
            _make_paired_sinusoidal_kernel
            if self._paired_output()
            else _make_musa_sinusoidal_kernel
        )
        return builder(self.seq_len, self.d_model, self.dtype_str)(cfg["threads"])

    def forward(self):
        compiled = self.program(self._compile)
        if self.device_index is None:
            out = compiled()
        else:
            with torch.musa.device(self.device_index):
                out = compiled()
        return out.reshape(self.seq_len, self.d_model)
