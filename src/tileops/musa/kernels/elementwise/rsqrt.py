"""Vectorized MP31 reciprocal square root for 16-bit storage."""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES


@tilelang.jit(
    target="musa",
    out_idx=[1],
    compile_flags=["--prec-sqrt=false"],
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False},
)
def rsqrt_16bit(elements, dtype, threads, packets=1):
    width = VECTOR_ACCESS_BYTES // 2
    tile = threads * width
    assert elements % (tile * packets) == 0
    lower = 0x0080 if dtype == "bfloat16" else 1
    infinity = 0x7F80 if dtype == "bfloat16" else 0x7C00

    @T.prim_func
    def main(source: T.Tensor((elements,), dtype), output: T.Tensor((elements,), dtype)):
        with T.Kernel(elements // (tile * packets), threads=threads) as block:
            lane = T.get_thread_binding()
            for packet in T.unroll(packets):
                start = (block * packets + packet) * tile + lane * width
                held = T.alloc_local((width,), dtype)
                result = T.alloc_local((width,), dtype)
                for item in T.vectorized(width):
                    held[item] = source[start + item]
                rare = T.alloc_var("bool", False)
                for item in T.unroll(width):
                    abs_bits = T.reinterpret(held[item], "uint16") & T.uint16(0x7FFF)
                    rare = rare | (abs_bits < T.uint16(lower)) | (abs_bits == T.uint16(infinity))
                if rare:
                    for item in T.unroll(width):
                        value = T.cast(held[item], "float32")
                        bits = T.reinterpret(value, "uint32")
                        magnitude = bits & T.uint32(0x7FFFFFFF)
                        if dtype == "bfloat16":
                            subnormal = magnitude < T.uint32(0x00800000)
                            mask = T.reinterpret(-T.cast(subnormal, "int32"), "uint32")
                            scale_up = T.reinterpret(
                                T.uint32(0x3F800000) ^ (mask & T.uint32(0x74000000)), "float32"
                            )
                            scale_down = T.reinterpret(
                                T.uint32(0x3F800000) ^ (mask & T.uint32(0x7A000000)), "float32"
                            )
                            regular = T.rsqrt(value * scale_up) * scale_down
                        else:
                            regular = T.rsqrt(value)
                        keep = (magnitude != 0) & (bits != T.uint32(0x7F800000))
                        keep_mask = T.reinterpret(-T.cast(keep, "int32"), "uint32")
                        zero_mask = T.reinterpret(-T.cast(magnitude == 0, "int32"), "uint32")
                        fixed = (T.reinterpret(regular, "uint32") & keep_mask) | (
                            (bits | T.uint32(0x7F800000)) & zero_mask
                        )
                        result[item] = T.cast(T.reinterpret(fixed, "float32"), dtype)
                else:
                    for item in T.unroll(width):
                        result[item] = T.cast(T.rsqrt(T.cast(held[item], "float32")), dtype)
                for item in T.vectorized(width):
                    output[start + item] = result[item]

    return main
