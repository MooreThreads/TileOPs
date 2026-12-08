import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.moe.call_spec import MGroupedGEMMFP8FwdInterface


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.device != right.device or not left.numel() or not right.numel():
        return False

    def byte_span(tensor):
        last = sum(
            (extent - 1) * stride
            for extent, stride in zip(tensor.shape, tensor.stride(), strict=True)
        )
        return (last + 1) * tensor.element_size()

    left_start, right_start = left.data_ptr(), right.data_ptr()
    return left_start < right_start + byte_span(right) and right_start < left_start + byte_span(
        left
    )


@functools.lru_cache(maxsize=32)
def _grouped_fp8_simt(groups, rows, columns, reduction):
    scale_k = reduction // 128

    @tilelang.jit(out_idx=[], target="musa")
    def build():
        @T.prim_func
        def main(
            a: T.Tensor((groups, rows, reduction), "float8_e4m3fn"),
            a_scale: T.Tensor((groups, rows, scale_k), "float32"),
            b: T.Tensor((groups, columns, reduction), "float8_e4m3fn"),
            b_scale: T.Tensor((groups, columns // 128, scale_k), "float32"),
            counts: T.Tensor((groups,), "int32"),
            output: T.Tensor((groups, rows, columns), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(rows, 32), groups, T.ceildiv(columns, 64), threads=128) as (
                tile_m,
                group,
                tile_n,
            ):
                a_shared = T.alloc_shared((32, 64), "bfloat16")
                b_shared = T.alloc_shared((64, 64), "bfloat16")
                partial = T.alloc_fragment((32, 64), "float32")
                result = T.alloc_fragment((32, 64), "float32")
                T.clear(result)
                for scale_index in T.serial(scale_k):
                    T.clear(partial)
                    for half in T.serial(2):
                        for i, d in T.Parallel(32, 64):
                            row = tile_m * 32 + i
                            index = scale_index * 128 + half * 64 + d
                            a_shared[i, d] = T.if_then_else(
                                (row < rows) & (row < counts[group]),
                                T.cast(a[group, row, index], "bfloat16"),
                                T.bfloat16(0),
                            )
                        for j, d in T.Parallel(64, 64):
                            column = tile_n * 64 + j
                            index = scale_index * 128 + half * 64 + d
                            b_shared[j, d] = T.cast(b[group, column, index], "bfloat16")
                        T.gemm(a_shared, b_shared, partial, transpose_B=True)
                    for i, j in T.Parallel(32, 64):
                        row = tile_m * 32 + i
                        column = tile_n * 64 + j
                        if (row < rows) & (row < counts[group]):
                            result[i, j] += (
                                partial[i, j]
                                * a_scale[group, row, scale_index]
                                * b_scale[group, column // 128, scale_index]
                            )
                for i, j in T.Parallel(32, 64):
                    row = tile_m * 32 + i
                    column = tile_n * 64 + j
                    if (row < rows) & (row < counts[group]):
                        output[group, tile_m * 32 + i, tile_n * 64 + j] = T.cast(
                            result[i, j], "bfloat16"
                        )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _grouped_fp8(
    groups, rows, columns, reduction, sm_count, contiguous=False, wide_contiguous=False
):
    """Keep FP8 native and rotate two physical barrier banks per shared slot on MP31."""
    if not contiguous and (rows % 32 or columns % 256):
        return _grouped_fp8_simt(groups, rows, columns, reduction)

    row_planes = groups * (rows // 128)
    prefill = not contiguous and rows % 128 == 0 and row_planes <= (sm_count + 7) // 8
    staged_store = wide_contiguous or (
        prefill and columns // 256 >= 3 * sm_count // 8 and reduction <= 16 * 128
    )
    block_m = 128 if prefill or wide_contiguous else 32
    block_n = 128 if columns % 256 or (prefill and not staged_store) else 256
    threads = 512 if staged_store else 256 if prefill else 128
    stages = 2 if staged_store or (not prefill and groups <= 16) else 3
    barriers = 2 * stages
    consumers = tuple(range(1, 1 + threads // 128))
    scale_k = reduction // 128
    dtype = "float8_e4m3fn"
    policy = T.GemmWarpPolicy.FullRow if prefill or wide_contiguous else T.GemmWarpPolicy.FullCol
    planes = 1 if contiguous else groups
    metadata_shape = (rows,) if contiguous else (groups,)

    @tilelang.jit(
        out_idx=[],
        target="musa",
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": True,
            "tl.disable_thread_storage_sync": True,
        },
    )
    def build():
        @T.macro
        def load(a, b, a_shared, b_shared, ready_a, ready_b, plane, group, row, column, scale):
            slot = scale % stages
            barrier = scale % barriers
            T.tma_copy(a[plane, row, scale * 128], a_shared[slot, :, :], barrier=ready_a[barrier])
            if not staged_store:
                T.barrier_arrive(ready_a[barrier])
            T.tma_copy(
                b[group, column, scale * 128],
                b_shared[slot, :, :],
                barrier=ready_b[barrier],
                outer_cache_policy="cache_persist",
            )
            T.barrier_arrive(ready_b[barrier])

        @T.prim_func
        def main(
            a: T.Tensor((planes, rows, reduction), dtype),
            a_scale: T.Tensor((planes, rows, scale_k), "float32"),
            b: T.Tensor((groups, columns, reduction), dtype),
            b_scale: T.Tensor((groups, columns // 128, scale_k), "float32"),
            layout_metadata: T.Tensor(metadata_shape, "int32"),
            output: T.Tensor((planes, rows, columns), "bfloat16"),
        ):
            with T.Kernel(columns // block_n, rows // block_m, planes, threads=128 + threads) as (
                tile_n,
                tile_m,
                plane,
            ):
                row = tile_m * block_m
                column = tile_n * block_n
                if contiguous:
                    group = layout_metadata[row]
                    active = (group >= 0) & (group < groups)
                else:
                    group = plane
                    active = row < layout_metadata[group]
                a_shared = T.alloc_shared((stages, block_m, 128), dtype)
                b_shared = T.alloc_shared((stages, block_n, 128), dtype)
                partial = T.alloc_fragment((block_m, block_n), "float32")
                result = T.alloc_fragment((block_m, block_n), "float32")
                row_scale = T.alloc_fragment((block_m,), "float32")
                col_scale = T.alloc_fragment((block_n // 128,), "float32")
                ready_a = T.alloc_barrier([1] * barriers)
                if staged_store:
                    ready_b = ready_a
                    store_shared = T.alloc_shared((block_m, block_n), "bfloat16")
                    store_ready = T.alloc_barrier(threads)
                else:
                    ready_b = T.alloc_barrier([1] * barriers)
                released = T.alloc_barrier([threads] * barriers)
                if active:
                    with T.ws(0):
                        for scale in T.serial(scale_k):
                            if scale >= stages:
                                previous = scale - stages
                                T.barrier_wait(
                                    released[previous % barriers], (previous // barriers) % 2
                                )
                            if T.get_thread_binding() == 0:
                                load(
                                    a,
                                    b,
                                    a_shared,
                                    b_shared,
                                    ready_a,
                                    ready_b,
                                    plane,
                                    group,
                                    row,
                                    column,
                                    scale,
                                )
                    with T.ws(*consumers):
                        T.clear(result)
                        for scale in T.serial(scale_k):
                            slot = scale % stages
                            barrier = scale % barriers
                            phase = (scale // barriers) % 2
                            for local_row in T.Parallel(block_m):
                                row_scale[local_row] = a_scale[plane, row + local_row, scale]
                            for local_block in T.Parallel(block_n // 128):
                                col_scale[local_block] = b_scale[
                                    group, column // 128 + local_block, scale
                                ]
                            T.barrier_wait(ready_a[barrier], phase)
                            if not staged_store:
                                T.barrier_wait(ready_b[barrier], phase)
                            T.gemm(
                                a_shared[slot, :, :],
                                b_shared[slot, :, :],
                                partial,
                                transpose_B=True,
                                clear_accum=True,
                                policy=policy,
                            )
                            T.barrier_arrive(released[barrier])
                            for local_row, local_col in T.Parallel(block_m, block_n):
                                result[local_row, local_col] += partial[local_row, local_col] * (
                                    row_scale[local_row] * col_scale[local_col // 128]
                                )
                        if staged_store:
                            T.copy(result, store_shared)
                            T.barrier_arrive(store_ready)
                            T.barrier_wait(store_ready, 0)
                            T.copy(store_shared, output[plane, row, column])
                        else:
                            T.copy(result, output[plane, row, column])

        return main

    return build()


class MusaMoEGroupedGEMMFP8Kernel(Kernel, MGroupedGEMMFP8FwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.kind == "contiguous":
            if (
                call.packing != "aligned"
                or call.metadata_kind != "per_row"
                or call.alignment % 32
                or call.m % 32
            ):
                return "requires whole 32-row tiles and aligned per-row expert metadata"
            leading_shape = (call.m,)
        elif call.kind == "masked" and call.max_m is not None:
            leading_shape = (call.num_groups, call.max_m)
        else:
            return "requires a masked or aligned contiguous expert layout"
        if call.ab_dtype != torch.float8_e4m3fn:
            return "requires float8_e4m3fn inputs"
        if call.k % 128 or call.n % 128:
            return "requires N and K divisible by 128"
        if call.a_scale_shape != (*leading_shape, call.k // 128):
            return "requires one A scale per row and 128 K values"
        if call.b_scale_shape != (call.num_groups, call.n // 128, call.k // 128):
            return "requires one B scale per 128 by 128 block"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call

    def forward(self, a, a_scale, b, b_scale, layout_metadata, out=None):
        call = self.call
        contiguous = call.kind == "contiguous"
        rows = call.m if contiguous else call.max_m
        if out is None:
            shape = (rows, call.n) if contiguous else (call.num_groups, rows, call.n)
            out = torch.empty(shape, dtype=torch.bfloat16, device=a.device)
        else:
            for name, tensor in (
                ("a", a),
                ("a_scale", a_scale),
                ("b", b),
                ("b_scale", b_scale),
                ("layout_metadata", layout_metadata),
            ):
                if _tensors_overlap(out, tensor):
                    raise ValueError(f"out must not overlap {name} in memory")
        if out.numel():
            input_view, scale_view, output_view = (
                (a.unsqueeze(0), a_scale.unsqueeze(0), out.unsqueeze(0))
                if contiguous
                else (a, a_scale, out)
            )
            wide_contiguous = (
                contiguous
                and call.arch == 31
                and call.alignment % 128 == 0
                and rows % 128 == 0
                and call.n % 256 == 0
                and call.k >= 2 * 128
                and (rows // 128) * (call.n // 256) >= call.sm_count
            )
            _grouped_fp8(
                call.num_groups, rows, call.n, call.k, call.sm_count, contiguous, wide_contiguous
            )(input_view, scale_view, b, b_scale, layout_metadata, output_view)
        return out
