"""Single-kernel INT4 dequantization and SQMMA for MP31 chunked prefill."""

import tilelang
import tilelang.language as T
from tilelang.layout import make_sqmma_swizzled_layout
from tilelang.tileop.base import GemmWarpPolicy

from tileops._csrc import csrc_include


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: False,
    },
    compile_flags=["-O3", *csrc_include("w4a16_store_pair.h", backend="musa")],
)
def w4a16_chunked_prefill(m, n, k):
    block_m, block_n, group_k, lanes_per_col = 128, 64, 128, 8
    groups = k // group_k
    words = group_k // 8

    @T.prim_func
    def main(
        activation: T.Tensor((m, k), "float16"),
        packed: T.Tensor((n, k // 8), "uint32"),
        scale: T.Tensor((n, groups), "float16"),
        zero: T.Tensor((n, groups), "uint8"),
        output: T.Tensor((m, n), "float16"),
    ):
        with T.Kernel(n // block_n, m // block_m, threads=block_n * lanes_per_col) as (tile, row):
            left = T.alloc_shared((block_m, group_k), "float16")
            raw = T.alloc_shared((1, block_n, words), "uint32")
            right = T.alloc_shared((block_n, group_k), "float16")
            acc = T.alloc_fragment((block_m, block_n), "float32")
            left_ready = T.alloc_barrier(1)
            raw_ready = T.alloc_barrier(1)
            lane = T.get_thread_binding()
            T.annotate_layout({right: make_sqmma_swizzled_layout(right, k_major=True)})
            T.clear(acc)
            for group in T.serial(groups):
                if lane == 0:
                    T.tma_copy(
                        activation[
                            row * block_m : (row + 1) * block_m,
                            group * group_k : (group + 1) * group_k,
                        ],
                        left,
                        barrier=left_ready[0],
                        inner_cache_policy="cache_persist",
                    )
                    T.barrier_arrive(left_ready[0])
                    T.tma_copy(
                        packed[
                            tile * block_n : (tile + 1) * block_n,
                            group * words : (group + 1) * words,
                        ],
                        raw[0, :, :],
                        barrier=raw_ready[0],
                    )
                    T.barrier_arrive(raw_ready[0])
                T.barrier_wait(raw_ready[0], group % 2)
                column = lane // lanes_per_col
                factor_value = scale[tile * block_n + column, group]
                offset_value = zero[tile * block_n + column, group]
                factor = T.cast(T.reinterpret(factor_value, "uint16"), "uint32") * T.uint32(0x10001)
                offset = (T.uint32(0x6400) + T.cast(offset_value, "uint32")) * T.uint32(0x10001)
                for item in T.unroll(words // lanes_per_col):
                    word = item * lanes_per_col + lane % lanes_per_col
                    bits = raw[0, column, word]
                    for pair in T.unroll(4):
                        position = word % 4 * 32 + word // 4 * 2 + pair * 8
                        half_bits = ((bits >> (pair * 4)) & T.uint32(0x000F000F)) | T.uint32(
                            0x64006400
                        )
                        values = (
                            T.reinterpret(half_bits, "float16x2")
                            - T.reinterpret(offset, "float16x2")
                        ) * T.reinterpret(factor, "float16x2")
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "tileops::tileops_w4_store_pair",
                                T.address_of(right[column, position]),
                                T.reinterpret(values, "uint32"),
                            )
                        )
                T.barrier_wait(left_ready[0], group % 2)
                T.sync_threads()
                T.gemm(left, right, acc, transpose_B=True, policy=GemmWarpPolicy.FullRow)
                T.sync_threads()
            T.copy(acc, output[row * block_m, tile * block_n])

    return main
