import tilelang
import tilelang.language as T
import torch

from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.moe.call_spec import MGroupedGEMMMXFP4FwdInterface
from tileops.musa.kernels.moe.grouped_gemm_fp8 import _tensors_overlap
from tileops.musa.kernels.moe.grouped_gemm_mxfp4_predecode import (
    BLOCK_M as PREDECODE_M,
)
from tileops.musa.kernels.moe.grouped_gemm_mxfp4_predecode import (
    BLOCK_N as PREDECODE_N,
)
from tileops.musa.kernels.moe.grouped_gemm_mxfp4_predecode import (
    predecode,
    uses_predecode,
)


@tilelang.jit(target="musa", out_idx=[], pass_configs={"tl.disable_warp_specialized": True})
def _mxfp4_grouped(rows, groups, columns, width, layout, capacity, alignment, e8m0, guarded):
    block_m, block_n, block_k = 16, 64, 32
    rows_per_tile = 1 if layout == "per_row" and not guarded else block_m
    row_tiles = T.ceildiv(capacity if layout == "masked" else rows, rows_per_tile)
    expert_planes = groups if layout == "masked" else 1
    scale_type = "uint8" if e8m0 else "float32"
    meta_rows = rows if layout == "per_row" else groups
    predecode_rows = T.ceildiv(rows, PREDECODE_M)
    predecode_cols = columns // PREDECODE_N
    flags = predecode_rows + groups * predecode_cols if guarded else meta_rows

    if layout == "physical_psum":
        tiling = GroupTiling(groups, block_m)
        row_tiles = min(rows, tiling.tile_upper_bound(rows))

        def segment_start(ends, group):
            prev_end = T.if_then_else(group > 0, ends[T.max(group - 1, 0)], 0)
            return T.ceildiv(prev_end, alignment) * alignment

        def tile_count(ends, group):
            count = T.min(ends[group], rows) - segment_start(ends, group)
            return T.ceildiv(T.max(count, 0), block_m)

        tile_cumsum = tiling.cumsum_by(tile_count)

    @T.macro
    def valid_row(meta, row, end, expert):
        if guarded:
            return (row < end) & (meta[T.min(row, rows - 1)] == expert)
        else:
            return row < end

    @T.prim_func
    def grouped_mxfp4(
        activation: T.Tensor((rows, width), "float8_e4m3fn"),
        activation_scale: T.Tensor((rows, width // 128), scale_type),
        weight: T.Tensor((groups, columns, width // 2), "uint8"),
        weight_scale: T.Tensor((groups, columns, width // 32), scale_type),
        meta: T.Tensor((meta_rows,), "int32"),
        unsafe: T.Tensor((flags,), "int32"),
        output: T.Tensor((rows, columns), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(columns, block_n), row_tiles, expert_planes, threads=128) as (
            column_tile,
            row_tile,
            plane,
        ):
            lhs = T.alloc_shared((block_m, block_k), "bfloat16")
            rhs = T.alloc_shared((block_n, block_k), "bfloat16")
            partial = T.alloc_fragment((block_m, block_n), "float32")
            result = T.alloc_fragment((block_m, block_n), "float32")
            expert = T.alloc_var("int32", plane)
            end = T.alloc_var("int32", rows)
            start = T.alloc_var("int32", 0)
            if layout == "masked":
                start = plane * capacity
                end = start + T.min(meta[plane], capacity)
            elif layout == "physical_psum":
                tile_ends = T.alloc_shared((groups + 1,), "int32")
                lo = T.alloc_local((1,), "int32")
                hi = T.alloc_local((1,), "int32")
                selected = T.alloc_local((1,), "int32")
                offset = T.alloc_local((1,), "int32")
                tile_cumsum(meta, tile_ends)
                end = 0
                if row_tile < tile_ends[groups]:
                    tiling.decode(row_tile, tile_ends, lo, hi, selected, offset)
                    expert = selected[0]
                    start = segment_start(meta, expert) + offset[0]
                    end = T.min(meta[expert], rows)
            else:
                expert = meta[row_tile * rows_per_tile]
                end = T.min((row_tile + 1) * rows_per_tile, rows)
            row_start = start if layout == "physical_psum" else start + row_tile * rows_per_tile
            column_start = column_tile * block_n
            active = T.alloc_var("bool", (row_start < end) & (expert >= 0) & (expert < groups))
            if guarded:
                row_bad = unsafe[row_start // PREDECODE_M] != 0
                expert_safe = T.min(T.max(expert, 0), groups - 1)
                col_bad = (
                    unsafe[
                        predecode_rows + expert_safe * predecode_cols + column_start // PREDECODE_N
                    ]
                    != 0
                )
                active = active & (row_bad | col_bad)
            if active:
                T.clear(result)
                for step in T.serial(width // block_k):
                    for row, inner in T.Parallel(block_m, block_k):
                        lhs[row, inner] = T.if_then_else(
                            valid_row(meta, row_start + row, end, expert),
                            T.cast(activation[row_start + row, step * block_k + inner], "bfloat16"),
                            T.cast(0, lhs.dtype),
                        )
                    for column, inner in T.Parallel(block_n, block_k):
                        byte = T.cast(
                            weight[
                                expert,
                                T.min(column_start + column, columns - 1),
                                step * (block_k // 2) + inner // 2,
                            ],
                            "int32",
                        )
                        code = (byte >> ((inner % 2) * 4)) & 15
                        magnitude = code & 7
                        value = T.if_then_else(
                            magnitude < 4,
                            T.cast(magnitude, "float32") * 0.5,
                            T.if_then_else(
                                magnitude < 6,
                                T.cast(magnitude - 2, "float32"),
                                T.cast(2 * magnitude - 8, "float32"),
                            ),
                        )
                        rhs[column, inner] = T.if_then_else(code < 8, value, -value)
                    T.gemm(lhs, rhs, partial, transpose_B=True, clear_accum=True)
                    for row, column in T.Parallel(block_m, block_n):
                        if (
                            valid_row(meta, row_start + row, end, expert)
                            and column_start + column < columns
                        ):
                            sa = activation_scale[row_start + row, step // 4]
                            sb = weight_scale[expert, column_start + column, step]
                            if e8m0:
                                exponent = T.cast(sa, "int32") + T.cast(sb, "int32") - 254
                                scale = T.reinterpret(
                                    T.cast(exponent + 1023, "uint64") << 52, "float64"
                                )
                                factor = T.if_then_else(
                                    (sa == 255) | (sb == 255),
                                    T.reinterpret(T.uint64(0x7FF8000000000000), "float64"),
                                    scale,
                                )
                            else:
                                factor = T.cast(sa, "float64") * T.cast(sb, "float64")
                            result[row, column] = T.cast(
                                T.cast(partial[row, column], "float64") * factor
                                + T.cast(result[row, column], "float64"),
                                "float32",
                            )
                for row, column in T.Parallel(block_m, block_n):
                    if (
                        valid_row(meta, row_start + row, end, expert)
                        and column_start + column < columns
                    ):
                        output[row_start + row, column_start + column] = result[row, column]

    return grouped_mxfp4


class MusaMoEGroupedGEMMMXFP4Kernel(Kernel, MGroupedGEMMMXFP4FwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.call = call
        self.predecode = uses_predecode(call)
        self.init_config()

    def _compile(self, _config):
        call = self.call
        return _mxfp4_grouped(
            call.m,
            call.num_groups,
            call.n,
            call.k,
            "masked" if call.kind == "masked" else call.metadata_kind,
            call.max_m,
            call.alignment,
            call.scale_dtype == torch.float8_e8m0fnu,
            self.predecode,
        )

    def forward(self, a, a_scale, b, b_scale, layout_metadata, out=None):
        if out is None:
            out = torch.empty((*a.shape[:-1], self.call.n), device=a.device, dtype=torch.bfloat16)
        elif any(
            _tensors_overlap(out, tensor) for tensor in (a, a_scale, b, b_scale, layout_metadata)
        ):
            raise ValueError("out must not overlap any input")
        if out.numel():
            if a_scale.dtype == torch.float8_e8m0fnu:
                a_scale, b_scale = a_scale.view(torch.uint8), b_scale.view(torch.uint8)
            a, a_scale, flat_out = a.flatten(0, -2), a_scale.flatten(0, -2), out.flatten(0, -2)
            unsafe = layout_metadata
            if self.predecode:
                unsafe = predecode(a, a_scale, b, b_scale, layout_metadata, flat_out)
            self.program(self._compile)(
                a,
                a_scale,
                b,
                b_scale,
                layout_metadata,
                unsafe,
                flat_out,
            )
        return out
