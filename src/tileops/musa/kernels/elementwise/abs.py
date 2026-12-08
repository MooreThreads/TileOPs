"""Packed sign clearing for aligned FP16 absolute value on MUSA."""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES


@tilelang.jit(target="musa", out_idx=[1])
def abs_fp16_packed(elements, threads):
    items = VECTOR_ACCESS_BYTES // 2
    tile = threads * items

    @T.prim_func
    def main(source: T.Tensor((elements,), "float16"), output: T.Tensor((elements,), "float16")):
        with T.Kernel(elements // tile, threads=threads) as block:
            start = block * tile + T.get_thread_binding() * items
            values = T.alloc_local((items,), "float16")
            for item in T.vectorized(items):
                values[item] = source[start + item]
            packed = T.view(values, (items // 2,), "uint32")
            for pair in T.unroll(items // 2):
                packed[pair] = packed[pair] & T.uint32(0x7FFF7FFF)
            for item in T.vectorized(items):
                output[start + item] = values[item]

    return main
