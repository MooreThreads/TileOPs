import functools
from dataclasses import replace

import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.moe.permute_contiguous import (
    MoEPrePermuteContiguousKernel as _MoEPrePermuteContiguousKernel,
)
from tileops._kernels.moe.permute_contiguous import (
    _copy_dtype,
    _make_aligned_gather,
    _make_aligned_per_row_scan,
    _make_parallel_tight_scan,
    _make_tight_scan,
    _make_token_gather,
)


@functools.lru_cache(maxsize=32)
def make_narrow_gather(num_tokens, physical_rows, hidden_size, dtype, zero_fill):
    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            hidden: T.Tensor((num_tokens, hidden_size), dtype),
            indices: T.Tensor((physical_rows,), "int32"),
            output: T.Tensor((physical_rows, hidden_size), dtype),
        ):
            with T.Kernel(physical_rows, threads=128) as (row,):
                for column in T.Parallel(128):
                    if column < hidden_size:
                        if zero_fill:
                            if indices[row] < num_tokens:
                                output[row, column] = hidden[indices[row], column]
                            else:
                                output[row, column] = T.Cast(dtype, 0)
                        else:
                            output[row, column] = hidden[indices[row], column]

        return main

    return build()


def _compile_musa(builder, *args, bf16=False):
    flags = ["-O3", "-DNDEBUG"]
    if bf16:
        flags.append("-DENABLE_BF16")
    return CompiledProgram(replace(builder, target="musa", compile_flags=flags).compile(*args))


class MoEPrePermuteContiguousKernel(_MoEPrePermuteContiguousKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def _compile(self, cfg):
        dtype = _copy_dtype(self.dtype)
        vector = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        scale_dtype = _copy_dtype(self.scale_dtype) if self.scale_groups else ""
        if self.layout_key != "tight_physical_psum":
            scan = _make_aligned_per_row_scan(
                self.num_tokens,
                self.numel,
                self.num_experts,
                self.top_k,
                self.alignment,
                self.capacity,
                self.has_weights,
            )
            gather_args = (self.num_tokens, self.capacity, self.hidden_size, dtype)
            if not self.scale_groups and 0 < self.hidden_size <= 128 and self.capacity > 0:
                gather = make_narrow_gather(*gather_args, True)
            else:
                builder = _make_aligned_gather(
                    *gather_args,
                    vector,
                    self.scale_groups,
                    scale_dtype,
                    rows_per_block=cfg["gather_rows_per_block"],
                )
                gather = _compile_musa(builder, bf16=True)
            return _compile_musa(scan, cfg["threads"]), gather, None

        splits = min(self.top_k, -(-self.build_target.sm_count // self.num_tokens))
        gather = _compile_musa(
            _make_token_gather(
                self.num_tokens,
                self.top_k,
                self.hidden_size,
                dtype,
                vector,
                splits,
                self.scale_groups,
                scale_dtype,
                self.has_weights,
            ),
            bf16=True,
        )
        routes_per_block = cfg["scan_routes_per_block"]
        if self.numel >= 8 * routes_per_block:
            builders, scan_blocks = _make_parallel_tight_scan(
                self.numel, self.num_experts, routes_per_block, cfg["parallel_scan_threads"]
            )
            return tuple(_compile_musa(builder) for builder in builders), gather, scan_blocks
        scan = _make_tight_scan(self.numel, self.num_experts)
        return _compile_musa(scan, cfg["threads"]), gather, None
