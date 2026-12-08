from math import gcd

import tilelang
import tilelang.language as T

from tileops._kernels.elementwise._division import approx_fdiv


@T.macro
def _log1p(value):
    """Correct log(1 + x) by the rounding residual of 1 + x.

    Recover the residual by subtracting the larger addend first. If the rounded
    sum is 1, returning x keeps tiny values and signed zero. Invalid sums use
    log's domain handling; above the fast divide range the correction is below
    the precision of the log.
    """
    rounded = T.alloc_var("float32", init=T.cast(1.0, "float32") + value)
    logarithm = T.log(rounded)
    residual = T.Select(value <= 1.0, value - (rounded - 1.0), 1.0 - (rounded - value))
    correction = approx_fdiv(residual, rounded)
    return T.Select(
        rounded == 1.0,
        value,
        T.Select(T.And(rounded > 0.0, rounded <= 2.0**126), logarithm + correction, logarithm),
    )


@tilelang.jit(out_idx=[1], target="musa")
def log1p_f32(elements: int, threads: int, num_per_thread: int):
    width = gcd(num_per_thread, 4)
    groups = num_per_thread // width
    block_size = threads * num_per_thread

    @T.prim_func
    def main(x: T.Tensor((elements,), "float32"), y: T.Tensor((elements,), "float32")):
        with T.Kernel(T.ceildiv(elements, block_size), threads=threads) as block:
            lane = T.get_thread_binding()
            if elements % block_size == 0 or (block + 1) * block_size <= elements:
                for group in T.unroll(groups):
                    values = T.alloc_local((width,), "float32")
                    col = block * block_size + (group * threads + lane) * width
                    for item in T.vectorized(width):
                        values[item] = x[col + item]
                    for item in T.unroll(width):
                        values[item] = _log1p(values[item])
                    for item in T.vectorized(width):
                        y[col + item] = values[item]
            else:
                for offset in T.Parallel(block_size):
                    index = block * block_size + offset
                    if index < elements:
                        y[index] = _log1p(x[index])

    return main
