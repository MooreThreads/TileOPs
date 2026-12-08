import functools

import tilelang
import tilelang.language as T
import torch
import triton
import triton.language as tl

from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.linear_attention.chunk_plan import CHUNK_SIZE


@triton.jit
def _state_kernel(
    WEIGHT,
    UPDATE,
    KEY,
    INITIAL,
    OFFSETS,
    STATES,
    VALUES,
    FINAL,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    CHUNK: tl.constexpr,
    VALUE_TILE: tl.constexpr,
):
    value_block = tl.program_id(0)
    sequence_head = tl.program_id(1)
    sequence = sequence_head // HEADS
    head = sequence_head % HEADS
    start = tl.load(OFFSETS + sequence).to(tl.int32)
    end = tl.load(OFFSETS + sequence + 1).to(tl.int32)
    length = end - start
    chunk_offset = tl.full((), 0, tl.int32)
    for prior in range(sequence):
        prior_length = tl.load(OFFSETS + prior + 1).to(tl.int32) - tl.load(OFFSETS + prior).to(
            tl.int32
        )
        chunk_offset += tl.cdiv(prior_length, CHUNK)
    values = value_block * VALUE_TILE + tl.arange(0, VALUE_TILE)
    feature = tl.arange(0, 64)
    row = tl.arange(0, CHUNK)
    base_state = (sequence * HEADS + head) * DIM * DIM
    state0 = tl.load(INITIAL + base_state + feature[:, None] * DIM + values[None, :]).to(tl.float32)
    state1 = tl.load(INITIAL + base_state + (feature[:, None] + 64) * DIM + values[None, :]).to(
        tl.float32
    )
    for index in range(tl.cdiv(length, CHUNK)):
        position = index * CHUNK + row
        active = position < length
        state_index = ((chunk_offset + index) * HEADS + head) * DIM * DIM
        tl.store(STATES + state_index + feature[:, None] * DIM + values[None, :], state0)
        tl.store(STATES + state_index + (feature[:, None] + 64) * DIM + values[None, :], state1)
        key_index = ((start + position[:, None]) * HEADS + head) * DIM + feature[None, :]
        left0 = tl.load(WEIGHT + key_index, active[:, None], 0)
        left1 = tl.load(WEIGHT + key_index + 64, active[:, None], 0)
        prediction = tl.dot(left0, state0.to(left0.dtype))
        prediction = tl.dot(left1, state1.to(left1.dtype), prediction)
        value_index = ((start + position[:, None]) * HEADS + head) * DIM + values[None, :]
        value = tl.load(UPDATE + value_index, active[:, None], 0).to(tl.float32) - prediction
        tl.store(VALUES + value_index, value, active[:, None])
        value_cast = value.to(left0.dtype)
        key0 = tl.load(KEY + key_index, active[:, None], 0)
        key1 = tl.load(KEY + key_index + 64, active[:, None], 0)
        state0 += tl.dot(tl.trans(key0), value_cast)
        state1 += tl.dot(tl.trans(key1), value_cast)
    tl.store(FINAL + base_state + feature[:, None] * DIM + values[None, :], state0)
    tl.store(FINAL + base_state + (feature[:, None] + 64) * DIM + values[None, :], state1)


class RegisterState:
    def __init__(self, heads, dim, total, sequences):
        self.heads = heads
        self.dim = dim
        self.total = total
        self.sequences = sequences

    def __call__(self, weight, update, key, initial, offsets):
        chunks = self.total // CHUNK_SIZE + self.sequences
        states = torch.empty(
            (chunks, self.heads, self.dim, self.dim), dtype=weight.dtype, device=weight.device
        )
        values = torch.empty_like(update)
        final = torch.empty_like(initial)
        _state_kernel[(triton.cdiv(self.dim, 32), self.sequences * self.heads)](
            weight,
            update,
            key,
            initial,
            offsets,
            states,
            values,
            final,
            self.heads,
            self.dim,
            CHUNK_SIZE,
            32,
            num_warps=4,
            num_stages=2,
        )
        return states, values, final


@functools.lru_cache(maxsize=64)
def output_program(heads, dim, total, sequences, dtype, offsets_dtype):
    chunk = CHUNK_SIZE
    tiling = GroupTiling(sequences, chunk)
    num_chunks = tiling.tile_upper_bound(total)

    @tilelang.jit(out_idx=[-1], compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            query: T.Tensor((1, total, heads, dim), dtype),
            attention: T.Tensor((1, total, heads, chunk), dtype),
            states: T.Tensor((num_chunks, heads, dim, dim), dtype),
            values: T.Tensor((1, total, heads, dim), dtype),
            offsets: T.Tensor((sequences + 1,), offsets_dtype),
            output: T.Tensor((1, total, heads, dim), dtype),
        ):
            with T.Kernel(num_chunks, heads, threads=256) as (index, head):
                tile_cum = T.alloc_shared((sequences + 1,), "int32")
                lo = T.alloc_local((1,), "int32")
                hi = T.alloc_local((1,), "int32")
                seq = T.alloc_local((1,), "int32")
                first = T.alloc_local((1,), "int32")
                query_shared = T.alloc_shared((chunk, dim), dtype)
                state_shared = T.alloc_shared((dim, dim), dtype)
                attention_shared = T.alloc_shared((chunk, chunk), dtype)
                value_shared = T.alloc_shared((chunk, dim), dtype)
                result = T.alloc_fragment((chunk, dim), "float32")
                tiling.cumsum_offsets(offsets, tile_cum)
                live = tile_cum[sequences]
                tiling.decode(T.min(index, live - 1), tile_cum, lo, hi, seq, first)
                base = T.cast(offsets[seq[0]], "int32") + first[0]
                rows = T.if_then_else(
                    index < live, T.min(chunk, T.cast(offsets[seq[0] + 1], "int32") - base), 0
                )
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
                    state_shared[row, col] = states[index, head, row, col]
                T.clear(result)
                T.gemm(query_shared, state_shared, result)
                T.gemm(attention_shared, value_shared, result)
                for row, col in T.Parallel(chunk, dim):
                    if row < rows:
                        output[0, base + row, head, col] = T.cast(result[row, col], dtype)

        return main

    return build()
