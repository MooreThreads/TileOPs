"""CTA-local packed W4A16 dots for low-wave MMA and narrow GEMV."""

import tilelang
import tilelang.language as T


def packed_dot_tile(m: int, groups: int) -> tuple[int, int, int]:
    shards = min(8, 2 ** (groups - 1).bit_length())
    columns = 8 // shards
    rows = min(m, 4) if groups <= 2 else 1
    return rows, columns, shards


@tilelang.jit(
    out_idx=[-1],
    pass_configs={"tl.disable_warp_specialized": True},
    compile_flags=["-O3"],
)
def packed_dot(m, n, k):
    groups = k // 128
    rows, columns, shards = packed_dot_tile(m, groups)

    @T.prim_func
    def main(
        activation: T.Tensor((m, k), "float16"),
        packed: T.Tensor((n, k // 8), "uint32"),
        scale: T.Tensor((n, groups), "float16"),
        zero: T.Tensor((n, groups), "uint8"),
        out: T.Tensor((m, n), "float16"),
    ):
        with T.Kernel(T.ceildiv(n, columns), T.ceildiv(m, rows), threads=128) as (block_n, block_m):
            thread = T.get_thread_binding()
            word = thread % 16
            shard = thread // 16 % shards
            local_column = thread // (16 * shards)
            column = block_n * columns + local_column
            row = block_m * rows
            acc = T.alloc_local((rows, 2), "float32")
            if shards > 1:
                partial = T.alloc_shared((rows, columns, shards), "float32")
            T.clear(acc)
            if column < n:
                for slab in T.serial(groups // shards):
                    group = slab * shards + shard
                    bits = packed[column, group * 16 + word]
                    factor = scale[column, group]
                    offset = T.cast(zero[column, group], "float16")
                    for pair in T.unroll(4):
                        position = group * 128 + word % 4 * 32 + pair * 8 + word // 4 * 2
                        for half in T.unroll(2):
                            quant = (bits >> (pair * 4 + half * 16)) & T.uint32(15)
                            weight = T.cast((T.cast(quant, "float16") - offset) * factor, "float32")
                            for local_row in T.unroll(rows):
                                if row + local_row < m:
                                    value = T.cast(
                                        activation[row + local_row, position + half], "float32"
                                    )
                                    acc[local_row, half] += weight * value
            for local_row in T.unroll(rows):
                result = T.alloc_var("float32", init=acc[local_row, 0] + acc[local_row, 1])
                for step in T.unroll(4):
                    result += T.shfl_down(result, 8 >> step, width=16)
                if shards == 1:
                    if word == 0 and row + local_row < m and column < n:
                        out[row + local_row, column] = T.cast(result, "float16")
                else:
                    if word == 0:
                        partial[local_row, local_column, shard] = result
            if shards > 1:
                T.sync_threads()
                if word == 0 and shard == 0 and column < n:
                    for local_row in T.unroll(rows):
                        if row + local_row < m:
                            total = T.alloc_var("float32", init=0)
                            for peer in T.unroll(shards):
                                total += partial[local_row, local_column, peer]
                            out[row + local_row, column] = T.cast(total, "float16")

    return main
