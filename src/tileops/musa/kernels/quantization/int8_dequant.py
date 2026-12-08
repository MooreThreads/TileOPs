import tilelang
import tilelang.language as T
from tvm import tirx

from tileops._kernels.constants import QUANT_SCALE_BLOCK, VECTOR_ACCESS_BYTES


def compile_dequant_fp16(builder, *args):
    """Keep the FP32 multiplication rounded before the FP16 cast in a dequant kernel."""

    def round_product(node):
        if node.dtype == "float16" and isinstance(node.value, tirx.Mul):
            product = node.value
            if product.dtype == "float32":
                return tirx.Cast(node.dtype, T.ieee_mul(product.a, product.b))
        return None

    prim = builder.get_tir(*args)
    body = tirx.stmt_functor.ir_transform(prim.body, None, round_product, ["tirx.Cast"])
    return tilelang.compile(
        prim.with_body(body),
        out_idx=builder.out_idx,
        target=builder.target,
        compile_flags=builder.compile_flags,
    )


@tilelang.jit(out_idx=[2], target="musa")
def dequant_per_tensor_direct(elements, dtype, threads, vectors, width):
    tile = threads * vectors * width
    full, tail = divmod(elements, tile)

    @T.prim_func
    def forward(
        q: T.Tensor((elements,), "int8"),
        scale: T.Tensor((1,), "float32"),
        out: T.Tensor((elements,), dtype),
    ):
        with T.Kernel(T.ceildiv(elements, tile), threads=threads) as block:
            factor = scale[0]
            if block < full:
                lane = T.get_thread_binding()
                codes = T.alloc_local((vectors, width), "int8")
                values = T.alloc_local((vectors, width), dtype)
                for group in T.unroll(vectors):
                    for item in T.vectorized(width):
                        offset = block * tile + (group * threads + lane) * width + item
                        codes[group, item] = q[offset]
                for group in T.unroll(vectors):
                    for item in T.unroll(width):
                        values[group, item] = T.cast(
                            T.cast(codes[group, item], "float32") * factor, dtype
                        )
                for group in T.unroll(vectors):
                    for item in T.vectorized(width):
                        offset = block * tile + (group * threads + lane) * width + item
                        out[offset] = values[group, item]
            if tail and block == full:
                for item in T.Parallel(tail):
                    offset = full * tile + item
                    out[offset] = T.cast(T.cast(q[offset], "float32") * factor, dtype)

    return forward


@tilelang.jit(out_idx=[2], target="musa")
def dequant_per_block_ragged_fp32(rows, cols):
    elements = rows * cols
    scale_cols = -(-cols // QUANT_SCALE_BLOCK)
    width = VECTOR_ACCESS_BYTES // 4
    threads = 128
    tile = threads * width
    full, tail = divmod(elements, tile)

    @T.prim_func
    def main(
        q: T.Tensor((elements,), "int8"),
        scale: T.Tensor((rows * scale_cols,), "float32"),
        out: T.Tensor((elements,), "float32"),
    ):
        with T.Kernel(T.ceildiv(elements, tile), threads=threads) as block:
            if block < full:
                index = block * tile + T.get_thread_binding() * width
                row = index // cols
                column = index % cols
                factor = scale[row * scale_cols + column // QUANT_SCALE_BLOCK]
                codes = T.alloc_local((width,), "int8")
                values = T.alloc_local((width,), "float32")
                for item in T.vectorized(width):
                    codes[item] = q[index + item]
                if (
                    column % QUANT_SCALE_BLOCK + width <= QUANT_SCALE_BLOCK
                    and column + width <= cols
                ):
                    for item in T.unroll(width):
                        values[item] = T.Cast("float32", codes[item]) * factor
                else:
                    for item in T.unroll(width):
                        pos = index + item
                        values[item] = (
                            T.Cast("float32", codes[item])
                            * scale[(pos // cols) * scale_cols + (pos % cols) // QUANT_SCALE_BLOCK]
                        )
                for item in T.vectorized(width):
                    out[index + item] = values[item]
            if tail and block == full:
                for item in T.Parallel(tail):
                    index = full * tile + item
                    out[index] = (
                        T.Cast("float32", q[index])
                        * scale[(index // cols) * scale_cols + (index % cols) // QUANT_SCALE_BLOCK]
                    )

    return main
