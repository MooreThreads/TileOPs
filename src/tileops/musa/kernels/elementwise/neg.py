"""Vector arithmetic for aligned FP16 negation on MUSA."""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES


@tilelang.jit(target="musa", out_idx=[1])
def neg_fp16(elements, threads):
    width = VECTOR_ACCESS_BYTES // 2
    tile = threads * width

    @T.prim_func
    def main(source: T.Tensor((elements,), "float16"), output: T.Tensor((elements,), "float16")):
        with T.Kernel(elements // tile, threads=threads) as block:
            start = block * tile + T.get_thread_binding() * width
            values = T.alloc_local((width,), "float16")
            for item in T.vectorized(width):
                values[item] = source[start + item]
            for item in T.vectorized(width):
                values[item] = -values[item]
            for item in T.vectorized(width):
                output[start + item] = values[item]

    return main
