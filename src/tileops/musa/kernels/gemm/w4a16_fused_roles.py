import tilelang
import tilelang.language as T

from tileops._csrc import csrc_include

FUSED_ROWS = 64
FUSED_COLS = 64
FUSED_GROUP = 128


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: False,
    },
    compile_flags=[
        "-O3",
        *csrc_include("w4a16_store_pair.h", "w4a16_publish_panel.h", backend="musa"),
    ],
)
def fused_roles(m, n, k):
    rows, cols, group, consumers, producers = FUSED_ROWS, FUSED_COLS, FUSED_GROUP, 128, 256
    groups, words_per_group, lanes_per_row = k // group, group // 8, producers // cols
    a_slots, b_slots = 4, 2
    dtype = "float16"
    assert m == rows and n % cols == k % group == 0 and groups >= a_slots

    @T.macro
    def fetch(a, left, ready, step):
        slot = step % a_slots
        T.tma_copy(
            a[:, step * group : (step + 1) * group],
            left[slot, :, :],
            barrier=ready[slot],
            inner_cache_policy="cache_persist",
        )
        T.barrier_arrive(ready[slot])

    @T.prim_func
    def w4a16_fused_roles(
        a: T.Tensor((m, k), dtype),
        packed: T.Tensor((n, k // 8), "uint32"),
        scale: T.Tensor((n, groups), dtype),
        zero: T.Tensor((n, groups), "uint8"),
        output: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(n // cols, threads=consumers + producers) as tile:
            lane = T.get_thread_binding()
            left = T.alloc_shared((a_slots, rows, group), dtype)
            right = T.alloc_shared((b_slots, cols, group), dtype)
            a_ready = T.alloc_barrier([1] * a_slots)
            b_ready = T.alloc_barrier([producers] * b_slots)
            consumed = T.alloc_barrier([consumers] * b_slots)
            acc = T.alloc_fragment((rows, cols), "float32")

            with T.ws(1, 2):
                if lane == consumers:
                    for start in T.unroll(b_slots):
                        fetch(a, left, a_ready, start)
                for step in T.serial(groups):
                    slot = step % b_slots
                    if step >= b_slots:
                        T.barrier_wait(consumed[slot], (step // b_slots - 1) % 2)
                    if lane == consumers and step + b_slots < groups:
                        fetch(a, left, a_ready, step + b_slots)
                    col = (lane - consumers) // lanes_per_row
                    row = tile * cols + col
                    factor = T.cast(T.reinterpret(scale[row, step], "uint16"), "uint32") * T.uint32(
                        0x10001
                    )
                    offset = (T.uint32(0x6400) + T.cast(zero[row, step], "uint32")) * T.uint32(
                        0x10001
                    )
                    for item in T.unroll(words_per_group // lanes_per_row):
                        word = item * lanes_per_row + lane % lanes_per_row
                        bits = packed[row, step * words_per_group + word]
                        for pair in T.unroll(4):
                            pos = word % 4 * 32 + word // 4 * 2 + pair * 8
                            quant = ((bits >> (pair * 4)) & T.uint32(0x000F000F)) | T.uint32(
                                0x64006400
                            )
                            value = (
                                T.reinterpret(quant, "float16x2")
                                - T.reinterpret(offset, "float16x2")
                            ) * T.reinterpret(factor, "float16x2")
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "tileops::tileops_w4_store_pair",
                                    T.address_of(right[slot, col, pos]),
                                    T.reinterpret(value, "uint32"),
                                )
                            )
                    T.evaluate(T.call_extern("handle", "tileops::w4a16_publish_panel"))
                    T.barrier_arrive(b_ready[slot])

            with T.ws(0):
                T.clear(acc)
                for step in T.serial(groups):
                    T.barrier_wait(a_ready[step % a_slots], step // a_slots % 2)
                    T.barrier_wait(b_ready[step % b_slots], step // b_slots % 2)
                    T.gemm(
                        left[step % a_slots, :, :],
                        right[step % b_slots, :, :],
                        acc,
                        transpose_B=True,
                        wg_wait=-1,
                    )
                    T.wait_sqmma()
                    T.barrier_arrive(consumed[step % b_slots])
                for row, col in T.Parallel(rows, cols):
                    output[row, tile * cols + col] = acc[row, col]

    return w4a16_fused_roles
