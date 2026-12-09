"""Aligned vector copies for unconverted MUSA concatenation."""

import math
from functools import cached_property

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS, VECTOR_ACCESS_BYTES
from tileops._kernels.indexing import ConcatKernel
from tileops.musa.kernels.constants import SM_RESIDENT_BLOCKS

_PAIR_THREADS = 64
_LINEAR_THREADS = 256
_LINEAR_VECTORS = 4
_UNCHECKED = {tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True}


@target_cache(maxsize=16)
def _pair_program(dtype, vec):
    rows = T.dynamic("rows", "int32")
    tiles = T.dynamic("tiles", "int32")

    @T.prim_func
    def pair_concat(
        out: T.Tensor((rows, 2, tiles, _PAIR_THREADS, vec), dtype),
        left: T.Tensor((rows, tiles, _PAIR_THREADS, vec), dtype),
        right: T.Tensor((rows, tiles, _PAIR_THREADS, vec), dtype),
    ):
        with T.Kernel(tiles, rows, threads=_PAIR_THREADS) as (column, row):
            lane = T.get_thread_binding()
            T.stg128(out[row, 0, column, lane, 0:vec], T.ldg128(left[row, column, lane, 0:vec]))
            T.stg128(out[row, 1, column, lane, 0:vec], T.ldg128(right[row, column, lane, 0:vec]))

    return tilelang.compile(pair_concat, out_idx=[], pass_configs=_UNCHECKED)


@target_cache(maxsize=16)
def _linear_program(dtype, vec, count):
    total = T.dynamic("total", "int32")
    chunks = [T.dynamic(f"chunks{index}", "int32") for index in range(count)]
    ends = [0]
    for span in chunks:
        ends.append(ends[-1] + span)

    def slot(index):
        return (
            T.Tensor((chunks[index], _LINEAR_VECTORS, _LINEAR_THREADS, vec), dtype)
            if index < count
            else None
        )

    @T.macro
    def copy(out, source, segment, block, lane):
        for item in T.unroll(_LINEAR_VECTORS):
            for word in T.vectorized(vec):
                out[block, item, lane, word] = source[block - ends[segment], item, lane, word]

    @T.prim_func
    def linear_concat(
        out: T.Tensor((total, _LINEAR_VECTORS, _LINEAR_THREADS, vec), dtype),
        first: slot(0),
        second: slot(1) = None,
        third: slot(2) = None,
        fourth: slot(3) = None,
    ):
        with T.Kernel(total, threads=_LINEAR_THREADS) as block:
            lane = T.get_thread_binding()
            if block < ends[1]:
                copy(out, first, 0, block, lane)
            else:
                if count > 1:
                    if block < ends[2]:
                        copy(out, second, 1, block, lane)
                    else:
                        if count > 2:
                            if block < ends[3]:
                                copy(out, third, 2, block, lane)
                            else:
                                if count > 3:
                                    copy(out, fourth, 3, block, lane)

    return tilelang.compile(linear_concat, out_idx=[], pass_configs=_UNCHECKED)


class MusaConcatKernel(ConcatKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def _compile_pair(self, _config):
        return _pair_program(self.dtype_str, self.vec)

    def _compile_linear(self, _config, count):
        return _linear_program(self.dtype_str, self.vec, count)

    @cached_property
    def _pair_wave(self):
        props = torch.musa.get_device_properties(self._build_device)
        per_mp = props.max_threads_per_multi_processor // _PAIR_THREADS
        resident = SM_RESIDENT_BLOCKS.get(self.build_target.arch, per_mp)
        return self.build_target.sm_count * min(per_mp, resident)

    def forward(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        if self.vec * self.dtype.itemsize != VECTOR_ACCESS_BYTES or any(
            dtype != self.dtype for dtype in self.dtypes
        ):
            return super().forward(tensors)

        rows = math.prod(tensors[0].shape[: self.dim])
        if not 0 < rows <= MAX_GRID_YZ_BLOCKS:
            return super().forward(tensors)
        present = [tensor for tensor in tensors if tensor.numel()]
        if not 2 <= len(present) <= 4:
            return super().forward(tensors)
        widths = [tensor.numel() // (rows * self.vec) for tensor in present]
        total = sum(widths)
        if rows * total * self.vec >= 2**31 or any(
            tensor.data_ptr() % VECTOR_ACCESS_BYTES for tensor in present
        ):
            return super().forward(tensors)

        pair_tiles, pair_tail = divmod(widths[0], _PAIR_THREADS)
        paired = (
            len(present) == 2
            and widths[0] == widths[1]
            and not pair_tail
            and rows * pair_tiles <= self._pair_wave
        )
        tile = _LINEAR_THREADS * _LINEAR_VECTORS
        linear = (
            rows == 1
            and total // tile >= self.build_target.sm_count
            and all(width % tile == 0 for width in widths)
        )
        if not (paired or linear):
            return super().forward(tensors)

        shape = list(tensors[0].shape)
        shape[self.dim] = sum(tensor.shape[self.dim] for tensor in tensors)
        out = torch.empty(shape, dtype=self.dtype, device=tensors[0].device)
        if paired:
            views = [tensor.view(rows, pair_tiles, _PAIR_THREADS, self.vec) for tensor in present]
            self.program(self._compile_pair)(
                out.view(rows, 2, pair_tiles, _PAIR_THREADS, self.vec), *views
            )
        else:
            view_shape = (-1, _LINEAR_VECTORS, _LINEAR_THREADS, self.vec)
            self.program(self._compile_linear, len(present))(
                out.view(view_shape), *(tensor.view(view_shape) for tensor in present)
            )
        return out
