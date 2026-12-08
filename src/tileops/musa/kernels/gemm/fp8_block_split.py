"""Split-K TileLang schedule for underfilled block-scaled FP8 grids on MP31."""

import tilelang
import tilelang.language as T

BLOCK_M = BLOCK_N = 64
BLOCK_K = 128
THREADS = 128


def split_count(m: int, n: int, k: int, sm_count: int) -> int:
    """Aim for two CTA waves without splitting a quantization block."""
    tiles = (-(-m // BLOCK_M)) * (-(-n // BLOCK_N))
    depth = k // BLOCK_K
    if m < BLOCK_M or n < BLOCK_N or k % BLOCK_K or depth < 4 or tiles >= sm_count:
        return 1
    wanted = -(-(2 * sm_count) // tiles)
    choices = [parts for parts in range(2, min(depth // 2, 16) + 1) if depth % parts == 0]
    return min(choices, key=lambda parts: abs(parts - wanted), default=1)


@tilelang.jit(out_idx=[-1], target="musa")
def partials(m, n, k, splits, b_scale_rows, dtype):
    scale_k = k // BLOCK_K
    steps = scale_k // splits
    scale_n = T.ceildiv(n, b_scale_rows)

    @T.prim_func
    def main(
        a: T.Tensor((m, k), dtype),
        b: T.Tensor((n, k), dtype),
        scale_a: T.Tensor((m, scale_k), "float32"),
        scale_b: T.Tensor((scale_n, scale_k), "float32"),
        scratch: T.Tensor((splits, m, n), "float32"),
    ):
        with T.Kernel(T.ceildiv(n, BLOCK_N), T.ceildiv(m, BLOCK_M), splits, threads=THREADS) as (
            block_n,
            block_m,
            part,
        ):
            left = T.alloc_shared((BLOCK_M, BLOCK_K), dtype)
            right = T.alloc_shared((BLOCK_N, BLOCK_K), dtype)
            acc = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")
            dot = T.alloc_fragment((BLOCK_M, BLOCK_N), "float32")
            sa = T.alloc_fragment((BLOCK_M,), "float32")
            sb = T.alloc_fragment((BLOCK_N,), "float32")
            row = block_m * BLOCK_M
            col = block_n * BLOCK_N
            T.clear(acc)
            for step in T.Pipelined(steps, num_stages=2):
                group = part * steps + step
                depth = group * BLOCK_K
                T.copy(a[row : row + BLOCK_M, depth : depth + BLOCK_K], left)
                T.copy(b[col : col + BLOCK_N, depth : depth + BLOCK_K], right)
                for i in T.Parallel(BLOCK_M):
                    sa[i] = T.if_then_else(row + i < m, scale_a[row + i, group], 0.0)
                for j in T.Parallel(BLOCK_N):
                    sb[j] = T.if_then_else(
                        col + j < n, scale_b[(col + j) // b_scale_rows, group], 0.0
                    )
                T.gemm(left, right, dot, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    acc[i, j] += dot[i, j] * sa[i] * sb[j]
            T.copy(acc, scratch[part, row : row + BLOCK_M, col : col + BLOCK_N])

    return main


@tilelang.jit(out_idx=[-1], target="musa")
def merge(m, n, splits, out_dtype):
    tile = THREADS * 4

    @T.prim_func
    def main(
        scratch: T.Tensor((splits, m * n), "float32"),
        out: T.Tensor((m * n,), out_dtype),
    ):
        with T.Kernel(T.ceildiv(m * n, tile), threads=THREADS) as block:
            acc = T.alloc_fragment((tile,), "float32")
            T.clear(acc)
            for part in T.unroll(splits):
                for lane in T.Parallel(tile):
                    offset = block * tile + lane
                    if offset < m * n:
                        acc[lane] += scratch[part, offset]
            T.copy(acc, out[block * tile : block * tile + tile])

    return main
