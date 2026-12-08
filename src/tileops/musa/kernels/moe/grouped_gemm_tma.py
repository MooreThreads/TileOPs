import functools

import tilelang
import tilelang.language as T
import torch
from tilelang import PassConfigKey


@functools.lru_cache(maxsize=32)
def schedule_program(groups, block_m, k, dtype, group_offset, total_groups):
    @tilelang.jit(out_idx=[])
    def build():
        rows = T.dynamic("rows")

        @T.prim_func
        def main(
            data: T.Tensor((rows, k), dtype),
            ends: T.Tensor((total_groups,), "int32"),
            schedule: T.Tensor((T.ceildiv(rows, block_m) + groups, 4), "int32"),
        ):
            with T.Kernel(T.ceildiv(rows, block_m) + groups, threads=32) as tile:
                expert = T.alloc_var("int32", groups)
                first = T.alloc_var("int32", 0)
                last = T.alloc_var("int32", rows)
                row = T.alloc_var("int32", 0)
                prefix = T.alloc_var("int32", 0)
                previous = T.alloc_var("int32", 0)
                if group_offset > 0:
                    previous = ends[group_offset - 1]
                for index in T.serial(groups):
                    end = ends[group_offset + index]
                    count = T.if_then_else(end > previous, T.ceildiv(end - previous, block_m), 0)
                    if (tile >= prefix) & (tile < prefix + count):
                        expert = index
                        first = previous
                        last = end
                        row = previous + (tile - prefix) * block_m
                    prefix += count
                    previous = end
                if expert == groups:
                    if group_offset + groups == total_groups:
                        first = previous
                        row = previous + (tile - prefix) * block_m
                    else:
                        first = rows
                        row = rows
                if T.get_thread_binding() == 0:
                    schedule[tile, 0] = expert
                    schedule[tile, 1] = first
                    schedule[tile, 2] = last
                    schedule[tile, 3] = row

        return main

    return build()


@functools.lru_cache(maxsize=32)
def grouped_gemm(
    groups,
    n,
    k,
    ab_dtype,
    cd_dtype,
    activation="none",
    *,
    panel,
    pair_rows=False,
    tile=None,
    column_schedule=False,
):
    total_groups = groups
    groups = panel
    gated = activation != "none"
    cols = n // 2 if gated else n
    block_m, block_n, block_k, stages, threads = (
        (128, 256, 64, 2 if gated else 3, 512) if tile is None else tile
    )
    consumers = tuple(range(1, 1 + threads // 128))
    col_tiles = cols // block_n
    schedule_columns = col_tiles if column_schedule else 1

    @tilelang.jit(
        out_idx=[],
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={
            PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            PassConfigKey.TL_DISABLE_TMA_LOWER: False,
            PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: True,
        },
    )
    def build():
        rows = T.dynamic("rows")

        @T.prim_func
        def main(
            data: T.Tensor((rows, k), ab_dtype),
            weight: T.Tensor((groups, n, k), ab_dtype),
            schedule: T.Tensor(
                ((T.ceildiv(rows, block_m) + groups) * schedule_columns, 4), "int32"
            ),
            output: T.Tensor((rows, cols), cd_dtype),
        ):
            row_tiles = T.ceildiv(rows, block_m) + groups
            with T.Kernel(col_tiles, row_tiles, threads=threads + 128) as (grid_col, grid_row):
                if pair_rows:
                    linear = grid_row * col_tiles + grid_col
                    pair = 2 * (grid_row // 2)
                    tile = T.min(pair + linear % 2, row_tiles - 1)
                    col_tile = T.if_then_else(
                        pair + 1 < row_tiles, linear // 2 % col_tiles, grid_col
                    )
                else:
                    tile = grid_row
                    col_tile = grid_col
                task = tile * col_tiles + col_tile if column_schedule else tile
                input_shared = T.alloc_shared((stages, block_m, block_k), ab_dtype)
                gate_shared = T.alloc_shared((stages, block_n, block_k), ab_dtype)
                update_shared = (
                    T.alloc_shared((stages, block_n, block_k), ab_dtype) if gated else gate_shared
                )
                input_ready = T.alloc_barrier([1] * stages)
                gate_ready = T.alloc_barrier([1] * stages)
                update_ready = T.alloc_barrier([1] * stages) if gated else gate_ready
                released = T.alloc_barrier([threads] * stages)
                gate_acc = T.alloc_fragment((block_m, block_n), "float32")
                update_acc = T.alloc_fragment((block_m, block_n), "float32") if gated else gate_acc
                row_base = schedule[task, 3]
                expert = schedule[task, 0]
                col_base = col_tile * block_n
                if row_base < rows:
                    with T.ws(0):
                        if T.get_thread_binding() == 0:
                            for step in T.serial(k // block_k):
                                slot = step % stages
                                if step >= stages:
                                    T.barrier_wait(released[slot], (step // stages % 2) ^ 1)
                                T.tma_copy(
                                    data[
                                        row_base : row_base + block_m,
                                        step * block_k : (step + 1) * block_k,
                                    ],
                                    input_shared[slot, :, :],
                                    barrier=input_ready[slot],
                                )
                                T.barrier_arrive(input_ready[slot])
                                T.tma_copy(
                                    weight[
                                        T.min(expert, groups - 1),
                                        col_base : col_base + block_n,
                                        step * block_k : (step + 1) * block_k,
                                    ],
                                    gate_shared[slot, :, :],
                                    barrier=gate_ready[slot],
                                    outer_cache_policy="cache_none",
                                )
                                T.barrier_arrive(gate_ready[slot])
                                if gated:
                                    T.tma_copy(
                                        weight[
                                            T.min(expert, groups - 1),
                                            cols + col_base : cols + col_base + block_n,
                                            step * block_k : (step + 1) * block_k,
                                        ],
                                        update_shared[slot, :, :],
                                        barrier=update_ready[slot],
                                    )
                                    T.barrier_arrive(update_ready[slot])
                    with T.ws(*consumers):
                        T.clear(gate_acc)
                        if gated:
                            T.clear(update_acc)
                        for step in T.serial(k // block_k):
                            slot = step % stages
                            phase = step // stages % 2
                            T.barrier_wait(input_ready[slot], phase)
                            T.barrier_wait(gate_ready[slot], phase)
                            T.gemm(
                                input_shared[slot, :, :],
                                gate_shared[slot, :, :],
                                gate_acc,
                                transpose_B=True,
                            )
                            if gated:
                                T.barrier_wait(update_ready[slot], phase)
                                T.gemm(
                                    input_shared[slot, :, :],
                                    update_shared[slot, :, :],
                                    update_acc,
                                    transpose_B=True,
                                )
                            T.barrier_arrive(released[slot])
                        for row, col in T.Parallel(block_m, block_n):
                            if (row_base + row >= schedule[task, 1]) & (
                                row_base + row < schedule[task, 2]
                            ):
                                if gated:
                                    gate = gate_acc[row, col]
                                    value = (
                                        gate
                                        * (0.5 + 0.5 * T.tanh(0.5 * gate))
                                        * update_acc[row, col]
                                    )
                                else:
                                    value = gate_acc[row, col]
                                output[row_base + row, col_base + col] = T.if_then_else(
                                    expert < groups,
                                    T.cast(value, cd_dtype),
                                    T.cast(0, cd_dtype),
                                )

        return main

    class Adapter:
        def __init__(self):
            self.schedules = (
                None
                if column_schedule
                else tuple(
                    schedule_program(groups, block_m, k, ab_dtype, offset, total_groups)
                    for offset in range(0, total_groups, groups)
                )
            )
            self.gemm = build()

        def __call__(self, data, weight, ends, output):
            rows = data.shape[0]
            schedule = torch.empty(
                ((rows + block_m - 1) // block_m + groups, 4), dtype=torch.int32, device=data.device
            )
            for index, offset in enumerate(range(0, total_groups, groups)):
                self.schedules[index](data, ends, schedule)
                self.gemm(data, weight.narrow(0, offset, groups), schedule, output)

    def factory(**kwargs):
        return Adapter()

    return factory
