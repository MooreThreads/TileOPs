import tilelang
import tilelang.language as T
import torch

from tileops._kernels.pool.max_pool1d import MaxPool1dKernel as _MaxPool1dKernel
from tileops._kernels.pool.max_pool1d import (
    MaxPool1dWithIndicesKernel as _MaxPool1dWithIndicesKernel,
)
from tileops.musa.kernels.pool._base import MusaPoolKernel, musa_pool_program


@T.macro
def _nan_max(lhs, rhs):
    return T.Select((lhs > rhs) | T.isnan(lhs), lhs, rhs)


@tilelang.jit(out_idx=[1], target="musa")
def _global_max_pool1d(rows: int, width: int, threads: int):
    panels = 2
    lanes = 16
    groups = threads // lanes
    block_rows = groups * panels
    vector = width // lanes
    levels = vector.bit_length() - 1

    @T.prim_func
    def main(x: T.Tensor((rows, width), "float16"), y: T.Tensor((rows, 1), "float16")):
        with T.Kernel(T.ceildiv(rows, block_rows), threads=threads) as block:
            thread = T.get_thread_binding()
            start_row = block * block_rows + thread // lanes * panels
            column = thread % lanes * vector
            values = T.alloc_local((panels, vector), "float16")
            local_max = T.alloc_local((vector,), "float32")
            result = T.alloc_local((panels,), "float16")
            for panel in T.unroll(panels):
                row = start_row + panel
                for item in T.vectorized(vector):
                    values[panel, item] = T.if_then_else(
                        rows % block_rows == 0 or row < rows,
                        x[row, column + item],
                        -T.infinity("float16"),
                    )
            for panel in T.unroll(panels):
                for item in T.unroll(vector):
                    local_max[item] = T.cast(values[panel, item], "float32")
                for level in T.unroll(levels):
                    offset = T.int32(vector // 2) >> level
                    for item in T.unroll(offset):
                        local_max[item] = _nan_max(local_max[item], local_max[item + offset])
                for hop in T.unroll(4):
                    offset = T.int32(lanes // 2) >> hop
                    local_max[0] = _nan_max(local_max[0], T.shfl_xor(local_max[0], offset, lanes))
                result[panel] = T.cast(local_max[0], "float16")
            if thread % lanes == 0 and (rows % block_rows == 0 or start_row < rows):
                if rows % panels == 0:
                    for panel in T.vectorized(panels):
                        y[start_row + panel, 0] = result[panel]
                else:
                    for panel in T.unroll(panels):
                        if start_row + panel < rows:
                            y[start_row + panel, 0] = result[panel]

    return main


class _MusaMaxPool1dKernel(MusaPoolKernel):
    def _build(self, call, dtype):
        return musa_pool_program(super()._build)(call, dtype)


class MaxPool1dKernel(_MusaMaxPool1dKernel, _MaxPool1dKernel):
    def _uses_vector_global_pool(self):
        call = self.call
        (width,) = call.size
        return (
            self.dtype == torch.float16
            and call.window == call.size
            and call.pad == (0,)
            and call.dilation == (1,)
            and width % 16 == 0
            and width // 16 in (1, 2, 4, 8)
        )

    @property
    def default_config(self):
        if self._uses_vector_global_pool():
            return {"block_ol": 1, "threads": 64}
        return super().default_config

    @property
    def autotune_configs(self):
        if self._uses_vector_global_pool():
            return [self.default_config]
        return super().autotune_configs

    def _compile(self, cfg):
        if self._uses_vector_global_pool():
            call = self.call
            return _global_max_pool1d(call.n * call.c_in, *call.size, cfg["threads"])
        return super()._compile(cfg)


class MaxPool1dWithIndicesKernel(_MusaMaxPool1dKernel, _MaxPool1dWithIndicesKernel):
    pass
