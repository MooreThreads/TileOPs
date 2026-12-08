"""Packed DeltaNet scan, pairing the two reads of each incoming state tile."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.linear_attention.chunk_plan import CHUNK_SIZE, launch_plan
from tileops.musa.kernels.linear_attention.chunk_prefill import prepare_inputs, solve_program
from tileops.musa.kernels.linear_attention.kda.chunk_programs import chunk_prepare_program


def paired_plan(call, initial_state, offsets):
    """Use the full-state scan when the packed grid fills one or two CTA waves."""
    if (
        call.arch != 31
        or call.dtype != torch.bfloat16
        or call.dim_k != 2 * CHUNK_SIZE
        or call.dim_v != call.dim_k
        or offsets is None
        or offsets.dtype != torch.int64
        or (initial_state is not None and initial_state.data_ptr() % 16)
    ):
        return None
    sequences = offsets.numel() - 1
    blocks = sequences * call.value_heads
    if not sequences or not (call.sm_count <= blocks <= 2 * call.sm_count):
        return None
    if call.batch * call.seq_len > 32 * sequences * CHUNK_SIZE:
        return None
    plan = launch_plan(call.dim_k, call.dtype.itemsize, sequences, call.smem_budget, call.arch)
    return plan if plan is not None and plan[1] == call.dim_v else None


@target_cache(maxsize=64)
def _paired_scan(value_heads, dim_k, dim_v, chunk, dtype, total, sequences):
    chunk_capacity = total // chunk + sequences
    policy = T.GemmWarpPolicy.FullCol

    @tilelang.jit(out_idx=[-2, -1], compile_flags=["-O3", "-DENABLE_BF16", "--use_fast_math"])
    def build():
        token_keys = (1, total, value_heads, dim_k)
        token_values = (1, total, value_heads, dim_v)
        state_shape = (sequences, value_heads, dim_k, dim_v)

        @T.prim_func
        def main(
            weight: T.Tensor(token_keys, dtype),
            update: T.Tensor(token_values, dtype),
            query: T.Tensor(token_keys, dtype),
            key: T.Tensor(token_keys, dtype),
            attention: T.Tensor((1, total, value_heads, chunk), dtype),
            decay: T.Tensor((chunk_capacity, value_heads, dim_k), "float32"),
            initial: T.Tensor(state_shape, "float32"),
            offsets: T.Tensor((sequences + 1,), "int64"),
            output: T.Tensor(token_values, dtype),
            final: T.Tensor(state_shape, "float32"),
        ):
            with T.Kernel(value_heads, sequences, threads=512) as (head, sequence):
                start = T.cast(offsets[sequence], "int32")
                length = T.cast(offsets[sequence + 1], "int32") - start
                state = T.alloc_fragment((dim_k, dim_v), "float32")
                state_shared = T.alloc_shared((dim_k, dim_v), dtype)
                paired = T.alloc_shared((2 * chunk, dim_k), dtype)
                key_shared = T.alloc_shared((chunk, dim_k), dtype)
                attention_shared = T.alloc_shared((chunk, chunk), dtype)
                residual = T.alloc_shared((chunk, dim_v), dtype)
                products = T.alloc_fragment((2 * chunk, dim_v), "float32")
                result = T.alloc_fragment((chunk, dim_v), "float32")
                increment = T.alloc_fragment((dim_k, dim_v), "float32")

                T.copy(initial[sequence, head, :, :], state)
                for index in T.serial(T.ceildiv(length, chunk)):
                    base = start + index * chunk
                    rows = T.min(chunk, length - index * chunk)
                    T.copy(state, state_shared)
                    for row, col in T.Parallel(chunk, dim_k):
                        paired[row, col] = T.if_then_else(
                            row < rows, weight[0, base + row, head, col], 0
                        )
                        paired[chunk + row, col] = T.if_then_else(
                            row < rows, query[0, base + row, head, col], 0
                        )
                        key_shared[row, col] = T.if_then_else(
                            row < rows, key[0, base + row, head, col], 0
                        )
                    for row, col in T.Parallel(chunk, chunk):
                        attention_shared[row, col] = T.if_then_else(
                            row < rows, attention[0, base + row, head, col], 0
                        )
                    T.gemm(paired, state_shared, products, policy=policy, clear_accum=True)
                    for row, col in T.Parallel(chunk, dim_v):
                        residual[row, col] = T.if_then_else(
                            row < rows,
                            T.cast(update[0, base + row, head, col], "float32")
                            - products[row, col],
                            0,
                        )
                    for row, col in T.Parallel(chunk, dim_v):
                        result[row, col] = products[chunk + row, col]
                    T.gemm(attention_shared, residual, result, policy=policy)
                    T.gemm(key_shared, residual, increment, transpose_A=True, clear_accum=True)
                    for row, col in T.Parallel(dim_k, dim_v):
                        state[row, col] += increment[row, col]
                    for row, col in T.Parallel(chunk, dim_v):
                        if row < rows:
                            output[0, base + row, head, col] = result[row, col]
                T.copy(state, final[sequence, head, :, :])

        return main

    return build()


def _programs(config, call, sequences, lean):
    total = call.batch * call.seq_len
    dtype = str(call.dtype).removeprefix("torch.")
    solve = CompiledProgram(solve_program(call, sequences, torch.int64, gate_mode="none"))
    prepare = CompiledProgram(
        chunk_prepare_program(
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
            beta_sigmoid=call.beta_sigmoid,
            allow_neg_eigval=call.allow_neg_eigval,
            no_swizzle=True,
        )
    )
    scan = CompiledProgram(
        _paired_scan(call.value_heads, call.dim_k, call.dim_v, CHUNK_SIZE, dtype, total, sequences)
    )
    return None, solve, prepare, scan


def run_paired_scan(kernel, call, q, k, v, beta, initial_state, offsets, plan):
    lean, _ = plan
    total = call.batch * call.seq_len
    sequences = offsets.numel() - 1
    programs = kernel.program(_programs, call, sequences, lean)
    _, _, _, scan = programs
    q, k, v, beta = (tensor.reshape(1, total, *tensor.shape[2:]) for tensor in (q, k, v, beta))
    gate = torch.empty((1, total, call.value_heads), dtype=torch.float32, device=q.device)
    if initial_state is None:
        initial_state = torch.zeros(
            (sequences, call.value_heads, call.dim_k, call.dim_v),
            dtype=torch.float32,
            device=q.device,
        )
    prepared = prepare_inputs(
        call, (q, k, v, gate, beta, offsets), programs=programs, gate_mode="none"
    )
    output, final_state = scan(*prepared, initial_state, offsets)
    return output.reshape(call.batch, call.seq_len, call.value_heads, call.dim_v), final_state
