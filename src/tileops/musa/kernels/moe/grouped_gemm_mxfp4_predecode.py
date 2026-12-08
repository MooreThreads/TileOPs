"""TileLang predecode and TME projection for aligned MXFP4 expert rows."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS
from tileops.musa.kernels.moe.grouped_gemm_tma import grouped_gemm

BLOCK_M, BLOCK_N, BLOCK_K, STAGES, CONSUMERS = 128, 256, 64, 3, 512
LOW_CODE, HIGH_CODE = 96, 159


def uses_predecode(call):
    tiles = (call.m + BLOCK_M - 1) // BLOCK_M
    operand_elements = max(call.m, call.num_groups * call.n) * call.k
    return (
        call.arch == 31
        and call.kind == "contiguous"
        and call.metadata_kind == "per_row"
        and call.alignment % BLOCK_M == 0
        and call.scale_dtype == torch.float8_e8m0fnu
        and call.m >= call.num_groups * (BLOCK_M // 2)
        and call.n % BLOCK_N == 0
        and tiles + call.num_groups <= MAX_GRID_YZ_BLOCKS
        and call.m <= 8 * MAX_GRID_YZ_BLOCKS
        and call.n <= 16 * MAX_GRID_YZ_BLOCKS
        and call.num_groups <= MAX_GRID_YZ_BLOCKS
        and operand_elements * 2 < 1 << 32
    )


@T.macro
def _exponent(code):
    return T.reinterpret(T.cast(code, "uint32") << 23, "float32")


@T.macro
def _unpack(raw, lane):
    packed = T.cast(raw, "int32")
    code = (packed >> ((lane % 2) * 4)) & 15
    magnitude = code & 7
    absolute = T.if_then_else(
        magnitude < 4,
        T.cast(magnitude, "float32") * 0.5,
        T.cast(T.if_then_else(magnitude < 6, magnitude - 2, 2 * magnitude - 8), "float32"),
    )
    return T.if_then_else(code < 8, absolute, -absolute)


@tilelang.jit(target="musa", out_idx=[])
def _activation_program(rows, width):
    row_tile, col_tile = 8, 128

    @T.prim_func
    def decode_activation(
        data: T.Tensor((rows, width), "float8_e4m3fn"),
        scales: T.Tensor((rows, width // 128), "uint8"),
        decoded: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(width, col_tile), T.ceildiv(rows, row_tile), threads=128) as (
            col_block,
            row_block,
        ):
            for rr, cc in T.Parallel(row_tile, col_tile):
                row = row_block * row_tile + rr
                col = col_block * col_tile + cc
                if row < rows:
                    value = T.cast(data[row, col], "float32") * _exponent(scales[row, col // 128])
                    decoded[row, col] = T.cast(value, "bfloat16")

    return decode_activation


@tilelang.jit(target="musa", out_idx=[])
def _weight_program(groups, columns, width):
    row_tile, col_tile = 16, 128

    @T.prim_func
    def decode_weight(
        data: T.Tensor((groups, columns, width // 2), "uint8"),
        scales: T.Tensor((groups, columns, width // 32), "uint8"),
        decoded: T.Tensor((groups, columns, width), "bfloat16"),
    ):
        with T.Kernel(
            T.ceildiv(width, col_tile), T.ceildiv(columns, row_tile), groups, threads=128
        ) as (col_block, row_block, expert):
            for rr, cc in T.Parallel(row_tile, col_tile):
                row = row_block * row_tile + rr
                col = col_block * col_tile + cc
                if row < columns:
                    lane = _unpack(data[expert, row, col // 2], col)
                    value = lane * _exponent(scales[expert, row, col // 32])
                    decoded[expert, row, col] = T.cast(value, "bfloat16")

    return decode_weight


@tilelang.jit(target="musa", out_idx=[])
def _unsafe_scales_program(rows, groups, columns, width):
    tiles = T.ceildiv(rows, BLOCK_M)
    col_tiles = columns // BLOCK_N
    a_steps, b_steps = width // 128, width // 32
    scan = 1024

    @T.prim_func
    def unsafe_scales(
        lhs: T.Tensor((rows, a_steps), "uint8"),
        rhs: T.Tensor((groups, columns, b_steps), "uint8"),
        unsafe: T.Tensor((tiles + groups * col_tiles,), "int32"),
    ):
        with T.Kernel(tiles + groups * col_tiles, threads=128) as tile:
            lanes = T.alloc_fragment((scan,), "int32")
            result = T.alloc_fragment((1,), "int32")
            T.clear(lanes)
            if tile < tiles:
                for chunk in T.serial(T.ceildiv(BLOCK_M * a_steps, scan)):
                    for lane in T.Parallel(scan):
                        index = chunk * scan + lane
                        row = tile * BLOCK_M + index // a_steps
                        code = T.if_then_else(
                            (index < BLOCK_M * a_steps) & (row < rows),
                            T.cast(lhs[row, index % a_steps], "int32"),
                            127,
                        )
                        lanes[lane] |= T.cast((code < LOW_CODE) | (code > HIGH_CODE), "int32")
            else:
                expert = (tile - tiles) // col_tiles
                column = (tile - tiles) % col_tiles * BLOCK_N
                for chunk in T.serial(T.ceildiv(BLOCK_N * b_steps, scan)):
                    for lane in T.Parallel(scan):
                        index = chunk * scan + lane
                        code = T.cast(
                            rhs[expert, column + index // b_steps, index % b_steps], "int32"
                        )
                        lanes[lane] |= T.cast((code < LOW_CODE) | (code > HIGH_CODE), "int32")
            T.reduce_max(lanes, result, dim=0)
            T.copy(result, unsafe[tile : tile + 1])

    return unsafe_scales


@tilelang.jit(target="musa", out_idx=[])
def _schedule_program(rows, groups, col_tiles):
    tiles = T.ceildiv(rows, BLOCK_M)
    tasks = (tiles + groups) * col_tiles

    @T.prim_func
    def schedule(
        layout: T.Tensor((rows,), "int32"),
        unsafe: T.Tensor((tiles + groups * col_tiles,), "int32"),
        work: T.Tensor((tasks, 4), "int32"),
    ):
        with T.Kernel(T.ceildiv(tasks, 64), threads=64) as block:
            for ii in T.Parallel(64):
                task = block * 64 + ii
                if task < tasks:
                    tile = task // col_tiles
                    column = task % col_tiles
                    first = tile * BLOCK_M
                    expert = T.if_then_else(first < rows, layout[T.min(first, rows - 1)], groups)
                    row_ok = unsafe[T.min(tile, tiles - 1)] == 0
                    col_ok = (
                        unsafe[tiles + T.min(T.max(expert, 0), groups - 1) * col_tiles + column]
                        == 0
                    )
                    active = (expert >= 0) & (expert < groups) & row_ok & col_ok
                    work[task, 0] = expert
                    work[task, 1] = first
                    work[task, 2] = T.min(first + BLOCK_M, rows)
                    work[task, 3] = T.if_then_else(active, first, rows)

    return schedule


@functools.lru_cache(maxsize=32)
def _predecode_programs(rows, groups, columns, width):
    projection = grouped_gemm(
        groups,
        columns,
        width,
        "bfloat16",
        "bfloat16",
        panel=groups,
        tile=(BLOCK_M, BLOCK_N, BLOCK_K, STAGES, CONSUMERS),
        column_schedule=True,
    )().gemm
    return (
        _activation_program(rows, width),
        _weight_program(groups, columns, width),
        _unsafe_scales_program(rows, groups, columns, width),
        _schedule_program(rows, groups, columns // BLOCK_N),
        projection,
    )


def predecode(a, a_scale, b, b_scale, metadata, out):
    rows, width = a.shape
    groups, columns, _ = b.shape
    tiles = (rows + BLOCK_M - 1) // BLOCK_M
    lhs = a.new_empty((rows, width), dtype=torch.bfloat16)
    rhs = b.new_empty((groups, columns, width), dtype=torch.bfloat16)
    work = metadata.new_empty(((tiles + groups) * (columns // BLOCK_N), 4))
    unsafe = metadata.new_empty((tiles + groups * (columns // BLOCK_N),))
    load_a, load_b, classify, schedule, gemm = _predecode_programs(rows, groups, columns, width)
    classify(a_scale, b_scale, unsafe)
    load_a(a, a_scale, lhs)
    load_b(b, b_scale, rhs)
    schedule(metadata, unsafe, work)
    gemm(lhs, rhs, work, out)
    return unsafe
