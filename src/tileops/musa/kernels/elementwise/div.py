"""Vectorized true division with a scalar remainder on MUSA."""

import tilelang
import tilelang.language as T

from tileops._csrc import csrc_include
from tileops._kernels.constants import VECTOR_ACCESS_BYTES

_VECTOR = VECTOR_ACCESS_BYTES // 2
_THREADS = 128
_CHUNKS = 2
_TILE = _THREADS * _CHUNKS * _VECTOR


def has_vector_tail(elements):
    return elements >= _TILE and elements % _VECTOR != 0


@tilelang.jit(
    target="musa",
    out_idx=[2],
    compile_flags=csrc_include("approx_math.h"),
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
)
def div_fp16_ragged(elements, quotient):
    full_blocks = elements // _TILE
    vector_end = elements // _VECTOR * _VECTOR

    @T.macro
    def run_vector(lhs, rhs, output, start):
        left = T.alloc_local((_VECTOR,), T.float16)
        right = T.alloc_local((_VECTOR,), T.float16)
        values = T.alloc_local((_VECTOR,), T.float16)
        for item in T.vectorized(_VECTOR):
            left[item] = lhs[start + item]
            right[item] = rhs[start + item]
        for item in T.unroll(_VECTOR):
            values[item] = quotient(left[item], right[item])
        for item in T.vectorized(_VECTOR):
            output[start + item] = values[item]

    @T.prim_func
    def main(
        lhs: T.Tensor((elements,), "float16"),
        rhs: T.Tensor((elements,), "float16"),
        output: T.Tensor((elements,), "float16"),
    ):
        with T.Kernel(T.ceildiv(elements, _TILE), threads=_THREADS) as block:
            offset = block * _TILE + T.get_thread_binding() * _VECTOR
            if block < full_blocks:
                for chunk in T.unroll(_CHUNKS):
                    run_vector(lhs, rhs, output, offset + chunk * _THREADS * _VECTOR)
            else:
                for chunk in T.unroll(_CHUNKS):
                    start = offset + chunk * _THREADS * _VECTOR
                    if start < vector_end:
                        run_vector(lhs, rhs, output, start)
                    elif start == vector_end:
                        for item in T.unroll(elements % _VECTOR):
                            output[start + item] = quotient(lhs[start + item], rhs[start + item])

    return main
