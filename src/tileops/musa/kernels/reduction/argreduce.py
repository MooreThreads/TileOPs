import tilelang
import tilelang.language as T
import torch
from tvm import tirx
from tvm.tirx.stmt_functor import ir_transform

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import STATIC_SHARED_BYTES, VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.reduction._primitives import FRAGMENT_ELEMS_PER_THREAD
from tileops._kernels.reduction.argreduce import (  # lint: import-boundary allow: reuse common index/NaN ordering.
    _make_block_reduce,
    _make_pair_ops,
    _ordering_key,
)
from tileops._kernels.streaming_load import load16


def _preserve_nan_check(node):
    """Test the FP32 magnitude bits before lowering folds the self-inequality away."""
    if isinstance(node, tirx.NE) and node.a.dtype == "float32" and node.a.same_as(node.b):
        bits = tirx.reinterpret("int32", node.a)
        return tirx.bitwise_and(bits, 0x7FFFFFFF) > 0x7F800000
    return None


class _ArgminProgram:
    """Reuse the inherited schedule and pair merge with a NaN-safe ordering key."""

    def __init__(self, program):
        self._program = program
        self.signature = program.signature

    def get_tir(self, *args, **kwargs):
        func = self._program.get_tir(*args, **kwargs)
        return func.with_body(ir_transform(func.body, None, _preserve_nan_check))

    def __call__(self, *args, **kwargs):
        program = self._program
        return tilelang.compile(
            self.get_tir(*args, **kwargs),
            out_idx=program.out_idx,
            execution_backend=program.execution_backend,
            target=program.target,
            target_host=program.target_host,
            verbose=program.verbose,
            pass_configs=program.pass_configs,
            compile_flags=program.compile_flags,
        )


def argmin_program(original):
    """Wrap only the input-ranking stage of the MUSA Argmin programs."""

    def program(self, call):
        return _ArgminProgram(original(self, call))

    return program


@tilelang.jit(out_idx=[1])
def argreduce_short_planes(planes: int, columns: int, take_min: bool):
    threads, width = 256 if take_min else 128, 2
    tile = threads * width

    @T.prim_func
    def main(x: T.Tensor((planes * columns,), "float16"), out: T.Tensor((columns,), "int64")):
        with T.Kernel(T.ceildiv(columns, tile), threads=threads) as block:
            lane = T.get_thread_binding()
            start = (block * threads + lane) * width
            values = T.alloc_local((planes, width), "float16")
            indices = T.alloc_local((width,), "int32")
            if columns % tile == 0 or start < columns:
                for plane in T.unroll(planes):
                    for slot in T.vectorized(width):
                        values[plane, slot] = x[plane * columns + start + slot]
                for slot in T.unroll(width):
                    best = T.alloc_local((1,), "float32")
                    best[0] = T.cast(values[0, slot], "float32")
                    indices[slot] = 0
                    for plane in T.unroll(planes - 1):
                        value = T.cast(values[plane + 1, slot], "float32")
                        better = value < best[0] if take_min else value > best[0]
                        if better or (T.isnan(value) and not T.isnan(best[0])):
                            best[0] = value
                            indices[slot] = plane + 1
                for slot in T.vectorized(width):
                    out[start + slot] = T.cast(indices[slot], "int64")

    return main


@target_cache(maxsize=64)
def musa_argreduce_output_kernel(
    M: int,
    N: int,
    inner_stride: int,
    op_kind: str,
    dtype: str,
):
    """Build the output-parallel kernel for a contiguous non-last-axis reduction: a thread takes
    outputs (every ``threads``-th of a block's ``block_m``) and walks the strided axis, so
    adjacent threads read adjacent addresses with no transpose. Where the span is one contiguous
    run of each axis position, it is staged in shared memory first in 16-byte vectors.
    """
    elem_bytes = getattr(torch, dtype).itemsize
    vec = VECTOR_ACCESS_BYTES // elem_bytes

    @tilelang.jit(out_idx=[1], target="musa")
    def _func(block_m: int, threads: int):
        ops = _make_pair_ops(N)
        key_of = _ordering_key(op_kind)
        per_thread = max(1, block_m // threads)
        span = per_thread * threads
        # Staging needs one contiguous run, no masked tail, and a tile within budget.
        stage = (
            span == block_m
            and M % span == 0
            and inner_stride % span == 0
            and N * span * elem_bytes <= STATIC_SHARED_BYTES
        )
        row_vectors = span // vec

        @T.prim_func
        def main(
            x: T.Tensor[(M * N,), dtype],
            out: T.Tensor[(M,), "int64"],  # noqa: F821
        ):
            with T.Kernel(T.ceildiv(M, span), threads=threads) as pid:
                tx = T.get_thread_binding()
                tile = T.alloc_shared((N, span if stage else 1), dtype)
                keys = T.alloc_local((per_thread,), "int32")
                indices = T.alloc_local((per_thread,), "int32")
                candidate = T.alloc_local((1,), "int32")

                if stage:
                    outer = (pid * span) // inner_stride
                    inner = (pid * span) % inner_stride
                    for step in T.unroll(T.ceildiv(N * row_vectors, threads)):
                        v = step * threads + tx
                        if v < N * row_vectors:
                            index = v // row_vectors
                            column = v % row_vectors * vec
                            load16(
                                tile,
                                (index, column),
                                x,
                                outer * N * inner_stride + index * inner_stride + inner + column,
                            )
                    T.sync_threads()

                for slot in T.serial(per_thread):
                    ops.set_identity(keys, indices, slot)

                for index in T.serial(N):
                    for slot in T.serial(per_thread):
                        column = slot * threads + tx
                        if stage:
                            candidate[0] = key_of(tile[index, column])
                            ops.advance(keys, indices, slot, candidate[0], index)
                        else:
                            row = pid * span + column
                            if row < M:
                                offset = (
                                    (row // inner_stride) * N * inner_stride
                                    + index * inner_stride
                                    + row % inner_stride
                                )
                                candidate[0] = key_of(x[offset])
                                ops.advance(keys, indices, slot, candidate[0], index)

                for slot in T.serial(per_thread):
                    row = pid * span + slot * threads + tx
                    if row < M:
                        out[row] = T.cast(indices[slot], "int64")

        return main

    return _func


@target_cache(maxsize=64)
def musa_argreduce_cta_kernel(M: int, N: int, op_kind: str, dtype: str, num_accumulators: int):
    """Build the block-per-row kernel used for long rows.

    Whole rows within the register budget use 16-byte vector loads. Ragged or
    larger rows use bounded scalar streaming, avoiding non-power-of-two fragment
    layouts. Both paths keep ascending per-thread indices for first-index ties.
    """
    vec = VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize

    @tilelang.jit(out_idx=[1], target="musa")
    def _func(threads: int):
        num_warps = threads // WARP_LANES
        iterations = (N + threads * num_accumulators - 1) // (threads * num_accumulators)
        held = threads * FRAGMENT_ELEMS_PER_THREAD >= N
        chunks = N // (threads * vec)
        vector_run = held and N % (threads * vec) == 0
        ops = _make_pair_ops(N)
        key_of = _ordering_key(op_kind)
        block_reduce = _make_block_reduce(ops, num_warps, num_accumulators)

        @T.prim_func
        def main(
            x: T.Tensor[(M, N), dtype],
            out: T.Tensor[(M,), "int64"],  # noqa: F821
        ):
            with T.Kernel(M, threads=threads) as row:
                tx = T.get_thread_binding()
                warp_keys = T.alloc_shared((num_warps,), "int32")
                warp_indices = T.alloc_shared((num_warps,), "int32")
                run = T.alloc_local((chunks * vec if vector_run else 1,), dtype)
                # ``num_accumulators`` slots either way, so both paths share the block reduction below.
                keys = T.alloc_local((num_accumulators,), "int32")
                indices = T.alloc_local((num_accumulators,), "int32")
                candidate = T.alloc_local((1,), "int32")
                best_key = T.alloc_local((1,), "int32")
                best_index = T.alloc_local((1,), "int32")
                ops.init_accumulators(keys, indices, num_accumulators)

                if vector_run:
                    for c in T.unroll(chunks):
                        load16(run, c * vec, x, (row, (c * threads + tx) * vec))
                    # A thread's columns ascend through its run.
                    for c in T.unroll(chunks):
                        for v in T.unroll(vec):
                            candidate[0] = key_of(run[c * vec + v])
                            ops.advance(
                                keys, indices, 0, candidate[0], (c * threads + tx) * vec + v
                            )
                else:
                    for iteration in T.serial(iterations):
                        for accumulator in T.serial(num_accumulators):
                            index = (
                                iteration * threads * num_accumulators + accumulator * threads + tx
                            )
                            if index < N:
                                candidate[0] = key_of(x[row, index])
                                ops.advance(keys, indices, accumulator, candidate[0], index)

                block_reduce(
                    keys,
                    indices,
                    best_key,
                    best_index,
                    warp_keys,
                    warp_indices,
                    tx,
                )
                if tx == 0:
                    out[row] = T.cast(best_index[0], "int64")

        return main

    return _func


def argreduce_rows_program(original):
    """Keep row planning but compile long rows without CUDA cluster operations."""

    def program(self, call):
        inherited = original(self, call)
        if self._cta:
            return musa_argreduce_cta_kernel(
                call.m, call.n, call.op_kind, self.dtype_str, self._NUM_ACCUMULATORS
            )
        return inherited

    return program


def argreduce_strided_program(self, call):
    """Compare scalar ordering keys instead of CUDA's packed min/max intrinsics."""
    return musa_argreduce_output_kernel(
        call.m, call.n, call.inner_stride, call.op_kind, self.dtype_str
    )
