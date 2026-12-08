"""TileLang embedding gather without CUDA streaming-load intrinsics."""

from functools import cached_property

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import WARP_LANES
from tileops._kernels.indexing import EmbeddingKernel
from tileops._kernels.tiling import align_up
from tileops.musa.kernels.constants import SM_RESIDENT_BLOCKS


@target_cache(maxsize=64)
def _embedding_program(
    dim, dtype, index_dtype, block_rows, block_vectors, vec, threads, min_blocks
):
    total = T.dynamic("total", "int64")
    rows = T.dynamic("rows", "int64")
    col_tiles = -(-(dim // vec) // block_vectors)
    tiles = T.ceildiv(total, block_rows) * col_tiles
    x_tiles = 1 << 20
    slots = block_rows * block_vectors

    @T.prim_func
    def gather(
        Index: T.Tensor((total,), index_dtype),
        Weight: T.Tensor((rows, dim), dtype),
        Out: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(T.min(tiles, x_tiles), T.ceildiv(tiles, x_tiles), threads=threads) as (
            bx,
            by,
        ):
            if min_blocks:
                T.annotate_min_blocks_per_sm(min_blocks)
            tid = T.get_thread_binding()
            tile = T.cast(by, "int64") * x_tiles + bx
            first_row = tile // col_tiles * block_rows
            first_vector = tile % col_tiles * block_vectors
            for step in T.unroll(T.ceildiv(slots, threads)):
                slot = step * threads + tid
                row = first_row + slot // block_vectors
                col = (first_vector + slot % block_vectors) * vec
                if slot < slots and row < total and col < dim:
                    table_row = T.cast(Index[row], "int64")
                    for lane in T.vectorized(vec):
                        Out[row, col + lane] = Weight[table_row, col + lane]

    return tilelang.compile(
        gather,
        out_idx=[2],
        target="musa",
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
    )


class MusaEmbeddingKernel(EmbeddingKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def __init__(self, dim, dtype, index_dtype, device_index=None):
        super().__init__(dim, dtype, index_dtype, device_index=device_index)
        self.index_dtype = self.dtype_to_str(index_dtype)

    @cached_property
    def build_target(self):
        target = super().build_target
        props = torch.musa.get_device_properties(self._build_device)
        return target._replace(
            threads_per_sm=props.max_threads_per_multi_processor,
            regs_per_sm=props.regs_per_multiprocessor,
        )

    def _resident(self, cfg: dict, threads: int, staged: bool = False) -> int:
        target = self.build_target
        per_mp = target.threads_per_sm // align_up(threads, WARP_LANES)
        return target.sm_count * min(per_mp, SM_RESIDENT_BLOCKS.get(target.arch, per_mp))

    def _compile(self, cfg: dict, threads: int, min_blocks: int):
        return _embedding_program(
            self.dim,
            self.dtype_str,
            self.index_dtype,
            cfg["block_rows"],
            cfg["block_vectors"],
            cfg["vec"],
            threads,
            min_blocks,
        )
