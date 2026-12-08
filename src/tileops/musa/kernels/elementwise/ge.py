"""Register-streamed comparison against a periodic row scalar."""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES

GE_VECTOR_WIDTH = VECTOR_ACCESS_BYTES // 2


@tilelang.jit(target="musa", out_idx=[2])
def periodic_row_compare(
    size, period, row_width, dtype, threads, reverse, not_equal=False, relation="ge"
):
    relation = "ne" if not_equal else relation
    width = GE_VECTOR_WIDTH
    tile = threads * width
    left_size, right_size = (period, size) if reverse else (size, period)

    @T.macro
    def compare(dense, bias, output, offset):
        scalar = T.alloc_var("float32", T.cast(bias[offset // row_width % period], "float32"))
        values = T.alloc_local((width,), dtype)
        result = T.alloc_local((width,), "int8")
        for item in T.vectorized(width):
            values[item] = dense[offset + item]
        for item in T.unroll(width):
            value = T.cast(values[item], "float32")
            if relation == "ne":
                result[item] = T.cast(value != scalar, "int8")
            elif relation == "eq":
                result[item] = T.cast(value == scalar, "int8")
            elif relation == "lt":
                if reverse:
                    result[item] = T.cast(scalar < value, "int8")
                else:
                    result[item] = T.cast(value < scalar, "int8")
            elif reverse:
                result[item] = T.cast(scalar >= value, "int8")
            else:
                result[item] = T.cast(value >= scalar, "int8")
        for item in T.vectorized(width):
            output[offset + item] = result[item]

    @T.prim_func
    def ge(
        left: T.Tensor((left_size,), dtype),
        right: T.Tensor((right_size,), dtype),
        output: T.Tensor((size,), "int8"),
    ):
        with T.Kernel(size // tile, threads=threads) as block:
            offset = block * tile + T.get_thread_binding() * width
            if reverse:
                compare(right, left, output, offset)
            else:
                compare(left, right, output, offset)

    return ge if relation == "ge" else ge.with_attr("global_symbol", relation)


ge_row_stream = periodic_row_compare
