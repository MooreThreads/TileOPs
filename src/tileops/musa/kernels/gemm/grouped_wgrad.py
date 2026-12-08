"""Double-buffered TME and register-strided epilogue for grouped TN on MP31."""

import tilelang
import tilelang.language as T

from tileops._csrc import csrc_include
from tileops.musa.kernels.gemm.grouped_tme import _TME_PASSES


@tilelang.jit(
    out_idx=[2],
    target="musa",
    pass_configs=_TME_PASSES,
    compile_flags=csrc_include("grouped_wgrad_store.h", backend="musa"),
)
def grouped_wgrad(groups: int, rows: int, n: int, k: int):
    """Use four 128x128 SQMMA squads; the LSU reads only the low half of each payload word."""
    block, block_k, threads = 256, 64, 512
    packet_k = 4 * block_k
    n_tiles, k_tiles = T.ceildiv(n, block), T.ceildiv(k, block)
    accum_layout = T.Fragment(
        (block, block),
        forward_fn=lambda row, col: (
            col // 128 * 256 + row // 128 * 128 + row % 16 * 8 + col % 8,
            row % 128 // 16 * 16 + col % 128 // 8,
        ),
    )

    @T.macro
    def pipe_packet(
        a, b, left, right, left_next, right_next, accum, ready, row, col, base, phase, first: bool
    ):
        T.tma_copy(a[base, row], left, barrier=ready[0])
        T.tma_copy(b[base, col], right, barrier=ready[0])
        T.barrier_arrive(ready[0])
        T.tma_copy(a[base + block_k, row], left_next, barrier=ready[1])
        T.tma_copy(b[base + block_k, col], right_next, barrier=ready[1])
        T.barrier_arrive(ready[1])
        T.barrier_wait(ready[0], phase)
        T.gemm(left, right, accum, transpose_A=True, clear_accum=first)
        T.sync_threads()
        T.tma_copy(a[base + 2 * block_k, row], left, barrier=ready[2])
        T.tma_copy(b[base + 2 * block_k, col], right, barrier=ready[2])
        T.barrier_arrive(ready[2])
        T.barrier_wait(ready[1], phase)
        T.gemm(left_next, right_next, accum, transpose_A=True)
        T.sync_threads()
        T.tma_copy(a[base + 3 * block_k, row], left_next, barrier=ready[3])
        T.tma_copy(b[base + 3 * block_k, col], right_next, barrier=ready[3])
        T.barrier_arrive(ready[3])
        T.barrier_wait(ready[2], phase)
        T.gemm(left, right, accum, transpose_A=True, wg_wait=-1)
        T.barrier_wait(ready[3], phase)
        T.gemm(left_next, right_next, accum, transpose_A=True)

    @T.prim_func
    def main(
        a: T.Tensor((rows, n), "float16"),
        b: T.Tensor((rows, k), "float16"),
        out: T.Tensor((groups, n, k), "float16"),
        sizes: T.Tensor((groups,), "int32"),
        offsets: T.Tensor((groups,), "int32"),
    ):
        with T.Kernel(n_tiles * k_tiles, groups, threads=threads) as (task, group):
            left = T.alloc_shared((block_k, block), "float16")
            right = T.alloc_shared((block_k, block), "float16")
            left_next = T.alloc_shared((block_k, block), "float16")
            right_next = T.alloc_shared((block_k, block), "float16")
            ready = T.alloc_barrier([threads] * 4)
            accum = T.alloc_fragment((block, block), "float32")
            T.annotate_layout({accum: accum_layout})
            row = task // k_tiles * block
            col = task % k_tiles * block
            base = offsets[group]
            size = sizes[group]

            full_tile = (row + block <= n) & (col + block <= k)
            packets = T.if_then_else(full_tile, size // packet_k, 0)
            if packets > 0:
                pipe_packet(
                    a, b, left, right, left_next, right_next, accum, ready, row, col, base, 0, True
                )
                for packet in T.serial(1, packets):
                    T.sync_threads()
                    pipe_packet(
                        a,
                        b,
                        left,
                        right,
                        left_next,
                        right_next,
                        accum,
                        ready,
                        row,
                        col,
                        base + packet * packet_k,
                        packet % 2,
                        False,
                    )
            else:
                T.clear(accum)
            for step in T.serial(packets * (packet_k // block_k), T.ceildiv(size, block_k)):
                T.sync_threads()
                for kk, mm in T.Parallel(block_k, block):
                    index = step * block_k + kk
                    left[kk, mm] = T.if_then_else(
                        (index < size) & (row + mm < n), a[base + index, row + mm], 0
                    )
                    right[kk, mm] = T.if_then_else(
                        (index < size) & (col + mm < k), b[base + index, col + mm], 0
                    )
                T.sync_threads()
                T.gemm(left, right, accum, transpose_A=True)

            if full_tile:
                lane = T.get_thread_binding()
                local_row = lane // 128 % 2 * 128 + lane % 128 // 8
                local_col = lane // 256 * 128 + lane % 8
                for stripe in T.unroll(8):
                    output_row = local_row + stripe * 16
                    T.call_extern(
                        "handle",
                        "tileops::store_wgrad_row",
                        T.address_of(out[group, row + output_row, col + local_col]),
                        T.address_of(accum[output_row, local_col]),
                    )
            else:
                for output_row, output_col in T.Parallel(block, block):
                    if row + output_row < n and col + output_col < k:
                        out[group, row + output_row, col + output_col] = accum[
                            output_row, output_col
                        ]

    return main
