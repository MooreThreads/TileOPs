import functools
import math

import tilelang
import tilelang.language as T

from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.transform import HadamardMultiPassKernel
from tileops._kernels.transform.hadamard_shared import (
    _hadamard_shared_rows_kernel,
    _rows_per_cta,
    _shared_rows_threads,
)


@functools.lru_cache(maxsize=4)
def _cast_to_float32(dtype):
    @tilelang.jit(out_idx=[1])
    def build():
        total = T.dynamic("total", "int64")

        @T.prim_func
        def main(x: T.Tensor((total,), dtype), y: T.Tensor((total,), "float32")):
            with T.Kernel(T.ceildiv(total, 1024), threads=128) as block:
                for offset in T.Parallel(1024):
                    index = block * 1024 + offset
                    if index < total:
                        y[index] = T.Cast("float32", x[index])

        return main

    return build()


class MusaHadamardMultiPassKernel(HadamardMultiPassKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(self, n, base_order, dtype, config=None, device_index=None):
        super().__init__(n, base_order, dtype, config=config, device_index=device_index)
        chunk = min(n // base_order, 8192)
        last_chunk = base_order == 1 and chunk == n
        out_dtype = self.dtype_str if last_chunk else "float32"
        scale = 1.0 / math.sqrt(n) if last_chunk else 1.0
        rows = _rows_per_cta(chunk)
        self._chunk = _hadamard_shared_rows_kernel(
            chunk, 1, "float32", out_dtype, scale, rows, _shared_rows_threads(chunk, rows)
        )

    def _launcher(self, cfg):
        cast = CompiledProgram(_cast_to_float32(self.dtype_str))
        transform = super()._launcher(cfg)

        def run(flat):
            return transform(cast(flat))

        return run


REGISTRY = {"HadamardTransformFwdOp": {"hadamard_multi_pass": MusaHadamardMultiPassKernel}}
