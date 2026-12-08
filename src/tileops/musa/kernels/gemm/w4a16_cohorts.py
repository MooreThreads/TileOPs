"""Single-CTA K-sliced W4A16 GEMM for MP31 decode."""

import tilelang
import tilelang.language as T
from tilelang.tileop.base import GemmWarpPolicy

from tileops._csrc import csrc_include

COHORT_ROWS, COHORT_COLUMNS, COHORT_MIN_GROUPS = 64, 16, 12


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: False,
    },
    compile_flags=["-O3", *csrc_include("w4a16_store_pair.h", backend="musa")],
)
def w4a16_cohorts(m, n, k):
    rows, columns, inner = COHORT_ROWS, COHORT_COLUMNS, 64
    lanes, slots, groups = 128, 4, k // 128
    groups_first, groups_second = (groups + 2) // 3, (groups + 1) // 3
    groups_third = groups - groups_first - groups_second

    @T.macro
    def fetch(activation, left, ready, part, start, step):
        k_begin = start * 128 + step * inner
        ready_slot = part * slots + step % slots
        T.tma_copy(
            activation[0:rows, k_begin : k_begin + inner],
            left[step % slots, :, :],
            barrier=ready[ready_slot],
            leader_scope_threads=lanes,
            inner_cache_policy="cache_persist",
            outer_cache_policy="cache_persist",
        )
        T.mbarrier_arrive(ready[ready_slot])

    @T.macro
    def run(
        activation,
        packed,
        scale,
        zero,
        left,
        right,
        accumulator,
        ready,
        decoded,
        tile,
        part,
        start,
        count,
    ):
        T.clear(accumulator)
        lane = T.get_thread_binding() % lanes
        column = lane // 8
        word_in_panel = lane % 8
        weight_row = tile * columns + column
        for initial in T.unroll(2):
            fetch(activation, left, ready, part, start, initial)
        for step in T.serial(count * 2):
            if step + 2 < count * 2:
                fetch(activation, left, ready, part, start, step + 2)
            slot = step % slots
            group = start + step // 2
            word = word_in_panel // 2 * 4 + word_in_panel % 2 + step % 2 * 2
            bits = packed[weight_row, group * 16 + word]
            scale_pair = T.cast(
                T.reinterpret(scale[weight_row, group], "uint16"), "uint32"
            ) * T.uint32(0x10001)
            zero_pair = (T.uint32(0x6400) + T.cast(zero[weight_row, group], "uint32")) * T.uint32(
                0x10001
            )
            for pair in T.unroll(4):
                position = word_in_panel % 2 * 32 + word_in_panel // 2 * 2 + pair * 8
                quant = ((bits >> (pair * 4)) & T.uint32(0x000F000F)) | T.uint32(0x64006400)
                values = (
                    T.reinterpret(quant, "float16x2") - T.reinterpret(zero_pair, "float16x2")
                ) * T.reinterpret(scale_pair, "float16x2")
                T.evaluate(
                    T.call_extern(
                        "handle",
                        "tileops::tileops_w4_store_pair",
                        T.address_of(right[slot, column, position]),
                        T.reinterpret(values, "uint32"),
                    )
                )
            T.mbarrier_arrive(decoded[part])
            T.mbarrier_wait_parity(decoded[part], step % 2)
            T.mbarrier_wait_parity(ready[part * slots + slot], step // slots % 2)
            T.wait_sqmma()
            T.gemm(
                left[slot, :, :],
                right[slot, :, :],
                accumulator,
                transpose_B=True,
                policy=GemmWarpPolicy.FullCol,
                wg_wait=-1,
            )
        T.wait_sqmma()

    @T.prim_func
    def main(
        activation: T.Tensor((m, k), "float16"),
        packed: T.Tensor((n, k // 8), "uint32"),
        scale: T.Tensor((n, groups), "float16"),
        zero: T.Tensor((n, groups), "uint8"),
        output: T.Tensor((m, n), "float16"),
    ):
        with T.Kernel(n // columns, threads=3 * lanes) as tile:
            left_first = T.alloc_shared((slots, rows, inner), "float16")
            left_second = T.alloc_shared((slots, rows, inner), "float16")
            left_third = T.alloc_shared((slots, rows, inner), "float16")
            right_first = T.alloc_shared((slots, columns, inner), "float16")
            right_second = T.alloc_shared((slots, columns, inner), "float16")
            right_third = T.alloc_shared((slots, columns, inner), "float16")
            first = T.alloc_fragment((rows, columns), "float32")
            second = T.alloc_fragment((rows, columns), "float32")
            third = T.alloc_fragment((rows, columns), "float32")
            second_shared = T.alloc_shared((rows, columns), "float32")
            third_shared = T.alloc_shared((rows, columns), "float32")
            ready = T.alloc_barrier([lanes] * (3 * slots))
            decoded = T.alloc_barrier([lanes] * 3)
            with T.ws(0):
                run(
                    activation,
                    packed,
                    scale,
                    zero,
                    left_first,
                    right_first,
                    first,
                    ready,
                    decoded,
                    tile,
                    0,
                    0,
                    groups_first,
                )
            with T.ws(1):
                run(
                    activation,
                    packed,
                    scale,
                    zero,
                    left_second,
                    right_second,
                    second,
                    ready,
                    decoded,
                    tile,
                    1,
                    groups_first,
                    groups_second,
                )
                T.copy(second, second_shared)
            with T.ws(2):
                run(
                    activation,
                    packed,
                    scale,
                    zero,
                    left_third,
                    right_third,
                    third,
                    ready,
                    decoded,
                    tile,
                    2,
                    groups_first + groups_second,
                    groups_third,
                )
                T.copy(third, third_shared)
            T.sync_threads()
            with T.ws(0):
                for row, col in T.Parallel(rows, columns):
                    if row < m:
                        output[row, tile * columns + col] = (
                            first[row, col] + second_shared[row, col] + third_shared[row, col]
                        )

    return main
