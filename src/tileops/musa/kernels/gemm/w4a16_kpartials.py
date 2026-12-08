"""Fused INT4 panels and FP32 K-partials for narrow MP31 W4A16 grids."""

import tilelang
import tilelang.language as T
from tilelang.tileop.base import GemmWarpPolicy

from tileops._csrc import csrc_include
from tileops.musa.kernels.gemm.w4a16_short_k import SHORT_K_COLS, SHORT_K_GROUP, SHORT_K_ROWS

KPARTIAL_SPLITS = 8
_A_SLOTS, _B_SLOTS, _A_LOOKAHEAD = 4, 2, 2


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: False,
    },
    compile_flags=["-O3", *csrc_include("w4a16_store_pair.h", backend="musa")],
)
def fused_partials(m, n, k, splits):
    rows, cols, depth = SHORT_K_ROWS, SHORT_K_COLS, SHORT_K_GROUP
    threads = 256
    groups, words = k // depth, depth // 8
    assert groups % splits == 0
    span = groups // splits
    lanes_per_column = threads // cols
    dtype = "float16"

    @T.macro
    def fetch(a, shared, ready, group, slot):
        T.tma_copy(
            a[0:rows, group * depth : (group + 1) * depth],
            shared[slot, :, :],
            barrier=ready[slot],
            inner_cache_policy="cache_persist",
        )
        T.barrier_arrive(ready[slot])

    @T.prim_func
    def fused_kpartials(
        a: T.Tensor((m, k), dtype),
        packed: T.Tensor((n, k // 8), "uint32"),
        scale: T.Tensor((n, groups), dtype),
        zero: T.Tensor((n, groups), "uint8"),
        out: T.Tensor((splits, m, n), "float32"),
    ):
        with T.Kernel(n // cols, splits, threads=threads) as (block, part):
            tx = T.get_thread_binding()
            lhs = T.alloc_shared((_A_SLOTS, rows, depth), dtype)
            rhs = T.alloc_shared((_B_SLOTS, cols, depth), dtype)
            ready = T.alloc_barrier([1] * _A_SLOTS)
            accum = T.alloc_fragment((rows, cols), "float32")
            T.clear(accum)
            if tx == 0:
                for initial in T.unroll(_A_LOOKAHEAD):
                    fetch(a, lhs, ready, part * span + initial, initial)
            for step in T.serial(span):
                group = part * span + step
                if tx == 0 and step + _A_LOOKAHEAD < span:
                    fetch(a, lhs, ready, group + _A_LOOKAHEAD, (step + _A_LOOKAHEAD) % _A_SLOTS)
                col = tx // lanes_per_column
                weight_row = block * cols + col
                factor = T.cast(
                    T.reinterpret(scale[weight_row, group], "uint16"), "uint32"
                ) * T.uint32(0x10001)
                offset = (T.uint32(0x6400) + T.cast(zero[weight_row, group], "uint32")) * T.uint32(
                    0x10001
                )
                for item in T.unroll(words // lanes_per_column):
                    word = item * lanes_per_column + tx % lanes_per_column
                    bits = packed[weight_row, group * words + word]
                    for pair in T.unroll(4):
                        pos = word % 4 * 32 + word // 4 * 2 + pair * 8
                        quant = ((bits >> (pair * 4)) & T.uint32(0x000F000F)) | T.uint32(0x64006400)
                        value = (
                            T.reinterpret(quant, "float16x2") - T.reinterpret(offset, "float16x2")
                        ) * T.reinterpret(factor, "float16x2")
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "tileops::tileops_w4_store_pair",
                                T.address_of(rhs[group % _B_SLOTS, col, pos]),
                                T.reinterpret(value, "uint32"),
                            )
                        )
                T.sync_threads()
                T.barrier_wait(ready[step % _A_SLOTS], step // _A_SLOTS % 2)
                T.wait_sqmma()
                T.gemm(
                    lhs[step % _A_SLOTS, :, :],
                    rhs[group % _B_SLOTS, :, :],
                    accum,
                    transpose_B=True,
                    policy=GemmWarpPolicy.Square,
                    wg_wait=-1,
                )
            T.wait_sqmma()
            for row, col in T.Parallel(rows, cols):
                if row < m:
                    out[part, row, block * cols + col] = accum[row, col]

    return fused_kpartials
