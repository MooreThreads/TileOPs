import functools

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import LOG2E, WARP_LANES


@target_cache(maxsize=32)
def gla_dense_decode(batch, heads, dim_k, dim_v, dtype, scale, has_initial_state, lane_group):
    value_tile = WARP_LANES
    threads = value_tile * lane_group
    value_tiles = dim_v // value_tile
    key_tile = dim_k // lane_group
    reduction_steps = lane_group.bit_length() - 1
    gate_shape = (batch, 1, heads, dim_k) if has_initial_state else (1,)
    state_shape = (batch, heads, dim_k, dim_v) if has_initial_state else (1,)

    @tilelang.jit(
        out_idx=[-2, -1],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "-DENABLE_BF16", "--use_fast_math"],
    )
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, 1, heads, dim_k), dtype),
            k: T.Tensor((batch, 1, heads, dim_k), dtype),
            v: T.Tensor((batch, 1, heads, dim_v), dtype),
            g: T.Tensor(gate_shape, dtype),
            initial_state: T.Tensor(state_shape, "float32"),
            output: T.Tensor((batch, 1, heads, dim_v), dtype),
            final_state: T.Tensor((batch, heads, dim_k, dim_v), "float32"),
        ):
            with T.Kernel(batch * heads * value_tiles, threads=threads) as (block,):
                lane = T.get_thread_binding()
                row = block // (heads * value_tiles)
                head = (block // value_tiles) % heads
                column = (block % value_tiles) * value_tile + lane // lane_group
                key_rank = lane % lane_group
                query_shared = T.alloc_shared((dim_k,), "float32")
                key_shared = T.alloc_shared((dim_k,), "float32")
                decay_shared = T.alloc_shared((dim_k,), "float32")
                acc = T.alloc_var("float32", init=0.0)

                for load_step in T.serial(T.ceildiv(dim_k, threads)):
                    index = lane + load_step * threads
                    if index < dim_k:
                        query_shared[index] = T.cast(q[row, 0, head, index], "float32") * scale
                        key_shared[index] = T.cast(k[row, 0, head, index], "float32")
                        if has_initial_state:
                            decay_shared[index] = T.exp2(
                                T.cast(g[row, 0, head, index], "float32") * LOG2E
                            )
                T.sync_threads()

                value = T.cast(v[row, 0, head, column], "float32")
                for step in T.serial(key_tile):
                    index = key_rank * key_tile + step
                    update = key_shared[index] * value
                    if has_initial_state:
                        updated = (
                            decay_shared[index] * initial_state[row, head, index, column] + update
                        )
                    else:
                        updated = update
                    final_state[row, head, index, column] = updated
                    acc += query_shared[index] * updated

                for stage in T.unroll(reduction_steps):
                    acc += T.shfl_down(acc, 1 << stage, width=lane_group)
                if key_rank == 0:
                    output[row, 0, head, column] = T.cast(acc, dtype)

        return main

    return build()


@functools.lru_cache(maxsize=128)
def gla_decode(batch, heads, dim_k, dim_v, dtype, scale, block_k, block_v, threads, key_splits=1):
    """One GLA decode step: a key loop split across ``key_splits`` thread groups.

    The recurrence is serial in the key dimension, but every key is independent once the
    output is written as ``o = scale * (sum_i q[i] exp(g[i]) S[i] + (q.k) v)``: each group
    owns a contiguous run of keys, accumulates its partial dot product, and the block sums
    the ``key_splits`` partials through shared memory. One block took all 128 keys on one
    thread each, which cost 56 us on serving-b1-h16 whatever the batch.
    """
    chunk = -(-dim_k // key_splits)

    @tilelang.jit(out_idx=[-2, -1])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, heads, dim_k), dtype),
            k: T.Tensor((batch, heads, dim_k), dtype),
            v: T.Tensor((batch, heads, dim_v), dtype),
            g: T.Tensor((batch, heads, dim_k), dtype),
            state: T.Tensor((batch, heads, dim_k, dim_v), dtype),
            output: T.Tensor((batch, heads, dim_v), dtype),
            next_state: T.Tensor((batch, heads, dim_k, dim_v), dtype),
        ):
            with T.Kernel(T.ceildiv(dim_v, block_v), heads, batch, threads=threads) as (
                block,
                head,
                row,
            ):
                partial = T.alloc_fragment((key_splits, block_v), "float32")
                partial_shared = T.alloc_shared((key_splits, block_v), "float32")
                T.clear(partial)
                for split, offset in T.Parallel(key_splits, block_v):
                    for step in T.serial(chunk):
                        index = split * chunk + step
                        if index < dim_k and block * block_v + offset < dim_v:
                            query = T.Cast("float32", q[row, head, index])
                            key = T.Cast("float32", k[row, head, index])
                            decay = T.exp(T.Cast("float32", g[row, head, index]))
                            value = T.Cast("float32", v[row, head, block * block_v + offset])
                            previous = T.Cast(
                                "float32", state[row, head, index, block * block_v + offset]
                            )
                            updated = decay * previous + key * value
                            next_state[row, head, index, block * block_v + offset] = T.Cast(
                                dtype, updated
                            )
                            partial[split, offset] += query * updated
                for split, offset in T.Parallel(key_splits, block_v):
                    partial_shared[split, offset] = partial[split, offset]
                T.sync_threads()
                for offset in T.Parallel(block_v):
                    if block * block_v + offset < dim_v:
                        total = T.alloc_var("float32")
                        total = 0.0
                        for split in T.serial(key_splits):
                            total += partial_shared[split, offset]
                        output[row, head, block * block_v + offset] = T.Cast(dtype, scale * total)

        return main

    return build()
