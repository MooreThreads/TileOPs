"""Register-resident ReLU for 16-bit MUSA inputs."""

import tilelang
import tilelang.language as T


def relu_16bit(value):
    dtype = str(value.dtype)
    bits = T.reinterpret(value, "uint16")
    infinity = T.uint16(0x7C00 if dtype == "float16" else 0x7F80)
    quiet_nan = T.uint16(0x7E00 if dtype == "float16" else 0x7FC0)
    is_nan = (bits & T.uint16(0x7FFF)) > infinity
    clamped = T.if_then_else(bits > T.uint16(0x8000), T.uint16(0), bits)
    return T.reinterpret(T.if_then_else(is_nan, quiet_nan, clamped), dtype)


@tilelang.jit(target="musa", out_idx=[1])
def relu_register(elements, dtype, threads, width, chunks):
    block = threads * width * chunks

    @T.prim_func
    def main(source: T.Tensor((elements,), dtype), output: T.Tensor((elements,), dtype)):
        with T.Kernel(elements // block, threads=threads) as cta:
            lane = T.get_thread_binding()
            held = T.alloc_local((chunks, width), dtype)
            for chunk in T.unroll(chunks):
                start = ((cta * chunks + chunk) * threads + lane) * width
                for item in T.vectorized(width):
                    held[chunk, item] = source[start + item]
            for chunk in T.unroll(chunks):
                for item in T.unroll(width):
                    held[chunk, item] = relu_16bit(held[chunk, item])
            for chunk in T.unroll(chunks):
                start = ((cta * chunks + chunk) * threads + lane) * width
                for item in T.vectorized(width):
                    output[start + item] = held[chunk, item]

    return main
