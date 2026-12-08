import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.linear_attention.chunk_plan import CHUNK_SIZE, launch_plan, packed_offsets
from tileops.musa.kernels.linear_attention.chunk_prefill import prepare_inputs, solve_program
from tileops.musa.kernels.linear_attention.deltanet_block_solve import block_solve_program
from tileops.musa.kernels.linear_attention.kda.chunk_programs import chunk_prepare_program


@functools.lru_cache(maxsize=64)
def state_program(heads, dim, total, sequences, dtype, value_tile):
    chunk = CHUNK_SIZE
    num_chunks = GroupTiling(sequences, chunk).tile_upper_bound(total)
    length = total // sequences
    chunks_per_sequence = (length + chunk - 1) // chunk

    @tilelang.jit(out_idx=[-3, -2, -1], compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            w: T.Tensor((1, total, heads, dim), dtype),
            u: T.Tensor((1, total, heads, dim), dtype),
            k: T.Tensor((1, total, heads, dim), dtype),
            initial: T.Tensor((sequences, heads, dim, dim), "float32"),
            offsets: T.Tensor((sequences + 1,), "int64"),
            states: T.Tensor((num_chunks, heads, dim, dim), dtype),
            values: T.Tensor((1, total, heads, dim), dtype),
            final: T.Tensor((sequences, heads, dim, dim), "float32"),
        ):
            with T.Kernel(sequences, heads, dim // value_tile, threads=256) as (seq, head, tile):
                start = seq * length
                column = tile * value_tile
                state_shared = T.alloc_shared((dim, value_tile), dtype)
                w_shared = T.alloc_shared((chunk, dim), dtype)
                k_shared = T.alloc_shared((chunk, dim), dtype)
                value_shared = T.alloc_shared((chunk, value_tile), dtype)
                state = T.alloc_fragment((dim, value_tile), "float32")
                prediction = T.alloc_fragment((chunk, value_tile), "float32")
                update = T.alloc_fragment((dim, value_tile), "float32")
                for row, col in T.Parallel(dim, value_tile):
                    state[row, col] = initial[seq, head, row, column + col]
                for index in T.serial(T.ceildiv(length, chunk)):
                    base = start + index * chunk
                    rows = T.min(chunk, length - index * chunk)
                    for row, col in T.Parallel(dim, value_tile):
                        state_shared[row, col] = T.cast(state[row, col], dtype)
                        states[seq * chunks_per_sequence + index, head, row, column + col] = T.cast(
                            state[row, col], dtype
                        )
                    for row, col in T.Parallel(chunk, dim):
                        w_shared[row, col] = T.if_then_else(
                            row < rows, w[0, base + row, head, col], T.cast(0, dtype)
                        )
                        k_shared[row, col] = T.if_then_else(
                            row < rows, k[0, base + row, head, col], T.cast(0, dtype)
                        )
                    T.clear(prediction)
                    T.gemm(w_shared, state_shared, prediction)
                    for row, col in T.Parallel(chunk, value_tile):
                        value_shared[row, col] = T.if_then_else(
                            row < rows,
                            T.cast(
                                T.cast(u[0, base + row, head, column + col], "float32")
                                - prediction[row, col],
                                dtype,
                            ),
                            T.cast(0, dtype),
                        )
                    T.sync_threads()
                    for row, col in T.Parallel(chunk, value_tile):
                        if row < rows:
                            values[0, base + row, head, column + col] = value_shared[row, col]
                    T.clear(update)
                    T.gemm(k_shared, value_shared, update, transpose_A=True)
                    for row, col in T.Parallel(dim, value_tile):
                        state[row, col] += update[row, col]
                for row, col in T.Parallel(dim, value_tile):
                    final[seq, head, row, column + col] = state[row, col]

        return main

    return build()


@functools.lru_cache(maxsize=64)
def fused_state_output_program(
    heads, dim, total, sequences, dtype, value_tile, offsets_dtype, varlen, threads=256
):
    chunk = CHUNK_SIZE
    length = total // sequences

    @tilelang.jit(out_idx=[-2, -1], compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            w: T.Tensor((1, total, heads, dim), dtype),
            u: T.Tensor((1, total, heads, dim), dtype),
            k: T.Tensor((1, total, heads, dim), dtype),
            initial: T.Tensor((sequences, heads, dim, dim), "float32"),
            offsets: T.Tensor((sequences + 1,), offsets_dtype),
            query: T.Tensor((1, total, heads, dim), dtype),
            attention: T.Tensor((1, total, heads, chunk), dtype),
            output: T.Tensor((1, total, heads, dim), dtype),
            final: T.Tensor((sequences, heads, dim, dim), "float32"),
        ):
            with T.Kernel(sequences, heads, dim // value_tile, threads=threads) as (
                seq,
                head,
                tile,
            ):
                start = T.cast(offsets[seq], "int32") if varlen else seq * length
                seq_length = T.cast(offsets[seq + 1] - offsets[seq], "int32") if varlen else length
                column = tile * value_tile
                state_shared = T.alloc_shared((dim, value_tile), dtype)
                w_shared = T.alloc_shared((chunk, dim), dtype)
                k_shared = T.alloc_shared((chunk, dim), dtype)
                value_shared = T.alloc_shared((chunk, value_tile), dtype)
                query_shared = T.alloc_shared((chunk, dim), dtype)
                attention_shared = T.alloc_shared((chunk, chunk), dtype)
                state = T.alloc_fragment((dim, value_tile), "float32")
                prediction = T.alloc_fragment((chunk, value_tile), "float32")
                update = T.alloc_fragment((dim, value_tile), "float32")
                result = T.alloc_fragment((chunk, value_tile), "float32")
                for row, col in T.Parallel(dim, value_tile):
                    state[row, col] = initial[seq, head, row, column + col]
                for index in T.serial(T.ceildiv(seq_length, chunk)):
                    base = start + index * chunk
                    rows = T.min(chunk, seq_length - index * chunk)
                    for row, col in T.Parallel(dim, value_tile):
                        state_shared[row, col] = T.cast(state[row, col], dtype)
                    for row, col in T.Parallel(chunk, dim):
                        w_shared[row, col] = T.if_then_else(
                            row < rows, w[0, base + row, head, col], T.cast(0, dtype)
                        )
                        k_shared[row, col] = T.if_then_else(
                            row < rows, k[0, base + row, head, col], T.cast(0, dtype)
                        )
                        query_shared[row, col] = T.if_then_else(
                            row < rows, query[0, base + row, head, col], T.cast(0, dtype)
                        )
                    for row, col in T.Parallel(chunk, chunk):
                        attention_shared[row, col] = T.if_then_else(
                            row < rows, attention[0, base + row, head, col], T.cast(0, dtype)
                        )
                    T.clear(prediction)
                    T.gemm(w_shared, state_shared, prediction)
                    for row, col in T.Parallel(chunk, value_tile):
                        value_shared[row, col] = T.if_then_else(
                            row < rows,
                            T.cast(
                                T.cast(u[0, base + row, head, column + col], "float32")
                                - prediction[row, col],
                                dtype,
                            ),
                            T.cast(0, dtype),
                        )
                    T.sync_threads()
                    T.clear(result)
                    T.gemm(query_shared, state_shared, result)
                    T.gemm(attention_shared, value_shared, result)
                    for row, col in T.Parallel(chunk, value_tile):
                        if row < rows:
                            output[0, base + row, head, column + col] = T.cast(
                                result[row, col], dtype
                            )
                    T.clear(update)
                    T.gemm(k_shared, value_shared, update, transpose_A=True)
                    for row, col in T.Parallel(dim, value_tile):
                        state[row, col] += update[row, col]
                for row, col in T.Parallel(dim, value_tile):
                    final[seq, head, row, column + col] = state[row, col]

        return main

    return build()


@functools.lru_cache(maxsize=64)
def output_program(heads, dim, length, sequences, dtype):
    chunk = CHUNK_SIZE
    chunks_per_sequence = (length + chunk - 1) // chunk
    total = length * sequences
    num_chunks = GroupTiling(sequences, chunk).tile_upper_bound(total)

    @tilelang.jit(out_idx=[-1], compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            query: T.Tensor((1, total, heads, dim), dtype),
            attention: T.Tensor((1, total, heads, chunk), dtype),
            states: T.Tensor((num_chunks, heads, dim, dim), dtype),
            values: T.Tensor((1, total, heads, dim), dtype),
            output: T.Tensor((1, total, heads, dim), dtype),
        ):
            with T.Kernel(chunks_per_sequence, sequences, heads, threads=256) as (index, seq, head):
                query_shared = T.alloc_shared((chunk, dim), dtype)
                state_shared = T.alloc_shared((dim, dim), dtype)
                attention_shared = T.alloc_shared((chunk, chunk), dtype)
                value_shared = T.alloc_shared((chunk, dim), dtype)
                result = T.alloc_fragment((chunk, dim), "float32")
                base = seq * length + index * chunk
                rows = T.min(chunk, length - index * chunk)
                for row, col in T.Parallel(chunk, dim):
                    query_shared[row, col] = T.if_then_else(
                        row < rows, query[0, base + row, head, col], T.cast(0, dtype)
                    )
                    value_shared[row, col] = T.if_then_else(
                        row < rows, values[0, base + row, head, col], T.cast(0, dtype)
                    )
                for row, col in T.Parallel(chunk, chunk):
                    attention_shared[row, col] = T.if_then_else(
                        row < rows, attention[0, base + row, head, col], T.cast(0, dtype)
                    )
                for row, col in T.Parallel(dim, dim):
                    state_shared[row, col] = states[
                        seq * chunks_per_sequence + index, head, row, col
                    ]
                T.clear(result)
                T.gemm(query_shared, state_shared, result)
                T.gemm(attention_shared, value_shared, result)
                for row, col in T.Parallel(chunk, dim):
                    if row < rows:
                        output[0, base + row, head, col] = T.cast(result[row, col], dtype)

        return main

    return build()


@functools.lru_cache(maxsize=1)
def _has_musa_triton():
    try:
        from triton.backends import backends
    except ImportError:
        return False
    return "mtgpu" in backends


def programs(config, call, sequences, offsets_dtype, use_register):
    total = call.batch * call.seq_len
    dtype = str(call.dtype).removeprefix("torch.")
    lean, _ = launch_plan(call.dim_k, call.dtype.itemsize, sequences, call.smem_budget, call.arch)
    prepare = chunk_prepare_program(
        call.heads,
        call.value_heads,
        call.dim_k,
        call.dim_v,
        CHUNK_SIZE,
        dtype,
        call.scale,
        call.l2norm,
        total,
        sequences,
        lean=lean,
        gate_mode="none",
        no_swizzle=True,
    )
    tile = min(call.dim_v, 64 if call.dim_k > 64 else 32)
    state_builder = (
        fused_state_output_program if call.dim_k == 128 and call.dim_v == 128 else state_program
    )
    if use_register:
        from tileops.musa.kernels.linear_attention.deltanet_varlen_register import (
            RegisterState,
        )
        from tileops.musa.kernels.linear_attention.deltanet_varlen_register import (
            output_program as varlen_output_program,
        )

        state = RegisterState(call.value_heads, call.dim_k, total, sequences)
    elif state_builder is fused_state_output_program:
        full_state_tile = (
            call.arch == 31
            and not call.varlen
            and dtype == "bfloat16"
            and call.l2norm
            and call.seq_len <= 320
            and sequences * call.value_heads == 64
        )
        state = state_builder(
            call.value_heads,
            call.dim_k,
            total,
            sequences,
            dtype,
            call.dim_v if full_state_tile else tile,
            str(offsets_dtype).removeprefix("torch."),
            call.varlen,
            threads=1024 if full_state_tile else 256,
        )
    else:
        state = state_builder(call.value_heads, call.dim_k, total, sequences, dtype, tile)
    output = output_program(call.value_heads, call.dim_k, call.seq_len, sequences, dtype)
    if use_register:
        output = varlen_output_program(
            call.value_heads,
            call.dim_k,
            total,
            sequences,
            dtype,
            str(offsets_dtype).removeprefix("torch."),
        )
        solve = block_solve_program(call, sequences, offsets_dtype)
    elif (
        not call.varlen
        and call.dim_k in (64, 128)
        and (
            call.dtype == torch.bfloat16
            or (
                call.dtype == torch.float16
                and call.l2norm
                and call.dim_k == 128
                and call.seq_len <= 320
            )
        )
        and not call.beta_sigmoid
        and not call.allow_neg_eigval
    ):
        solve = block_solve_program(call, sequences, offsets_dtype)
    else:
        solve = solve_program(call, sequences, offsets_dtype, gate_mode="none")
    return (
        None,
        CompiledProgram(solve),
        CompiledProgram(prepare),
        state if use_register else CompiledProgram(state),
        CompiledProgram(output),
    )


def run(kernel, call, q, k, v, beta, initial_state, cu_seqlens):
    total = call.batch * call.seq_len
    offsets = packed_offsets(call.batch, call.seq_len, cu_seqlens, q.device)
    sequences = offsets.numel() - 1
    q, k, v, beta = (tensor.reshape(1, total, *tensor.shape[2:]) for tensor in (q, k, v, beta))
    use_register = (
        call.varlen
        and call.dim_k == call.dim_v == 128
        and call.dtype in (torch.float16, torch.bfloat16)
        and not call.beta_sigmoid
        and not call.allow_neg_eigval
        and _has_musa_triton()
    )
    compiled = kernel.program(programs, call, sequences, offsets.dtype, use_register)
    gate = torch.empty((1, total, call.value_heads), dtype=torch.float32, device=q.device)
    if initial_state is None:
        initial_state = torch.zeros(
            (sequences, call.value_heads, call.dim_k, call.dim_v),
            dtype=torch.float32,
            device=q.device,
        )
    w, u, qg, kg, aqk, _ = prepare_inputs(
        call, (q, k, v, gate, beta, offsets), programs=compiled[:4], gate_mode="none"
    )
    if use_register:
        states, values, final = compiled[3](w, u, kg, initial_state, offsets)
        output = compiled[4](qg, aqk, states, values, offsets)
    elif call.dim_k == 128 and call.dim_v == 128:
        output, final = compiled[3](w, u, kg, initial_state, offsets, qg, aqk)
    else:
        states, values, final = compiled[3](w, u, kg, initial_state, offsets)
        output = compiled[4](qg, aqk, states, values)
    return output.reshape(call.batch, call.seq_len, call.value_heads, call.dim_v), final
