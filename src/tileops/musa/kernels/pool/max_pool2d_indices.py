"""MUSA max pooling with value/index pairs per lane."""

import tilelang
import tilelang.language as T

from tileops._kernels.pool.common import shaped
from tileops._kernels.pool.max_pool2d import (
    MaxPool2dWithIndicesKernel as _MaxPool2dWithIndicesKernel,
)
from tileops.musa.kernels.pool._base import MusaPoolKernel, musa_pool_program


@tilelang.jit(out_idx=[1, 2], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def musa_max_pool2d_indices_pairs(planes: int, height: int, width: int, dtype: str):
    """Compute adjacent 3x3/s2 outputs together while retaining source positions."""
    out_h, out_w = height // 2, width // 2
    pairs = out_w // 2
    total = planes * out_h * pairs
    threads = 256
    index_dtype = "int32" if height * width <= 2**31 else "int64"

    @T.prim_func
    def main(
        source: T.Tensor((planes, height, width), dtype),
        output: T.Tensor((planes, out_h, out_w), dtype),
        indices: T.Tensor((planes, out_h, out_w), "int64"),
    ):
        with T.Kernel(T.ceildiv(total, threads), threads=threads) as block:
            pair = block * threads + T.get_thread_binding()
            if total % threads == 0 or pair < total:
                plane_row, pair_col = pair // pairs, pair % pairs
                plane, row = plane_row // out_h, plane_row % out_h
                col = pair_col * 4
                out_col = pair_col * 2
                top = row * 2 - 1
                left = col - 1
                best = T.alloc_local((2,), "float32")
                position = T.alloc_local((2,), index_dtype)
                first_row = T.cast(T.max(0, top), index_dtype) * width
                best[0] = -T.infinity("float32")
                best[1] = -T.infinity("float32")
                position[0] = first_row + T.max(0, left)
                position[1] = first_row + left + 2
                for tap_h in T.unroll(3):
                    ih = top + tap_h
                    if ih >= 0 and ih < height:
                        left_value = T.if_then_else(
                            left >= 0,
                            T.cast(source[plane, ih, left], "float32"),
                            -T.infinity("float32"),
                        )
                        values = T.alloc_local((4,), dtype)
                        for tap_w in T.vectorized(4):
                            values[tap_w] = source[plane, ih, col + tap_w]
                        for tap_w in T.unroll(3):
                            even = (
                                left_value if tap_w == 0 else T.cast(values[tap_w - 1], "float32")
                            )
                            odd = T.cast(values[tap_w + 1], "float32")
                            even_take = T.isnan(even) or even > best[0]
                            odd_take = T.isnan(odd) or odd > best[1]
                            best[0] = T.if_then_else(even_take, even, best[0])
                            best[1] = T.if_then_else(odd_take, odd, best[1])
                            position[0] = T.if_then_else(
                                even_take,
                                T.cast(ih, index_dtype) * width + left + tap_w,
                                position[0],
                            )
                            position[1] = T.if_then_else(
                                odd_take,
                                T.cast(ih, index_dtype) * width + left + tap_w + 2,
                                position[1],
                            )
                for slot in T.vectorized(2):
                    output[plane, row, out_col + slot] = T.cast(best[slot], dtype)
                    indices[plane, row, out_col + slot] = T.cast(position[slot], "int64")

    return main


class MaxPool2dWithIndicesKernel(MusaPoolKernel, _MaxPool2dWithIndicesKernel):
    _build = staticmethod(musa_pool_program(_MaxPool2dWithIndicesKernel._build))

    @property
    def autotune_configs(self):
        return [self.default_config]

    def forward(self, x):
        self._require_devices(x=x)
        call = self.call
        program = self.program(self._compile, x.storage_offset() % 4 == 0)
        out = program(x.reshape(call.n * call.c_in, *call.size))
        return shaped(out, (call.n, call.c_in, *self.out))

    def _compile(self, cfg, aligned):
        call = self.call
        h_in, w_in = call.size
        if (
            aligned
            and call.window == (3, 3)
            and call.stride == (2, 2)
            and call.pad == call.dilation == (1, 1)
            and not call.ceil_mode
            and h_in % 2 == 0
            and w_in % 4 == 0
        ):
            return musa_max_pool2d_indices_pairs(call.n * call.c_in, h_in, w_in, self.dtype_str)
        return super()._compile(cfg)
