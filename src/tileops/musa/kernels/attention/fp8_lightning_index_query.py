"""MUSA query preparation with shared-memory Hadamard butterflies."""

import math

import tilelang
import tilelang.language as T

from tileops._kernels.attention.fp8_lightning_index_query import FP8LightningIndexQueryKernel
from tileops._kernels.build_target import target_cache
from tileops._kernels.quantization.group_quant import (
    e2m1_scale_exponent,
    e2m1_value,
    exponent_scale,
    ue8m0_scale_exponent,
)


@target_cache(maxsize=32)
def index_query(heads, dim, rotary_half, weights_dtype, offset_tensor):
    rows = T.dynamic("rows")
    table = T.dynamic("table")
    groups = dim // 32
    rope_start = dim - 2 * rotary_half
    normalization = 1 / math.sqrt(dim)

    @tilelang.jit(target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.macro
        def body(q, weights, cos, sin, offset, out, folded):
            with T.Kernel(rows, threads=128) as row:
                values = T.alloc_shared((dim,), "float32")
                scratch = T.alloc_shared((dim,), "float32")
                fake = T.alloc_shared((dim,), "bfloat16")
                scales = T.alloc_shared((groups,), "uint32")
                row_scale = T.alloc_shared((1,), "uint32")
                peak = T.alloc_local((1,), "float32")
                at = T.max(
                    T.int64(0),
                    T.min(
                        T.cast(row // heads, "int64") + T.cast(offset, "int64"),
                        T.cast(table - 1, "int64"),
                    ),
                )
                for col in T.Parallel(dim):
                    if col < rope_start:
                        values[col] = T.cast(q[row, col], "float32")
                    else:
                        pair = (col - rope_start) // 2
                        lo = T.cast(q[row, rope_start + 2 * pair], "float32")
                        hi = T.cast(q[row, rope_start + 2 * pair + 1], "float32")
                        c, s = cos[at, pair], sin[at, pair]
                        rotated = T.if_then_else(
                            (col - rope_start) % 2 == 0,
                            T.ieee_fmaf(lo, c, -T.ieee_mul(hi, s)),
                            T.ieee_fmaf(lo, s, T.ieee_mul(hi, c)),
                        )
                        values[col] = T.cast(T.cast(rotated, "bfloat16"), "float32")
                T.sync_threads()
                for stage in T.unroll(dim.bit_length() - 1):
                    for col in T.Parallel(dim):
                        peer = col ^ (1 << stage)
                        scratch[col] = T.if_then_else(
                            (col & (1 << stage)) == 0,
                            values[col] + values[peer],
                            values[peer] - values[col],
                        )
                    T.sync_threads()
                    T.copy(scratch, values)
                    T.sync_threads()
                for col in T.Parallel(dim):
                    values[col] = T.cast(T.cast(values[col] * normalization, "bfloat16"), "float32")
                T.sync_threads()
                if T.get_thread_binding() < groups:
                    group = T.get_thread_binding()
                    peak[0] = 0
                    for col in T.serial(32):
                        peak[0] = T.max(peak[0], T.abs(values[group * 32 + col]))
                    scales[group] = e2m1_scale_exponent(peak[0])
                T.sync_threads()
                for col in T.Parallel(dim):
                    exponent = scales[col // 32]
                    reciprocal = exponent_scale(T.uint32(254) - exponent)
                    fake[col] = T.cast(
                        e2m1_value(values[col] * reciprocal) * exponent_scale(exponent),
                        "bfloat16",
                    )
                T.sync_threads()
                if T.get_thread_binding() == 0:
                    peak[0] = T.float32(1e-4)
                    for col in T.serial(dim):
                        peak[0] = T.max(peak[0], T.abs(T.cast(fake[col], "float32")))
                    row_scale[0] = ue8m0_scale_exponent(peak[0])
                    folded[row] = T.cast(weights[row], "float32") * exponent_scale(row_scale[0])
                T.sync_threads()
                for col in T.Parallel(dim):
                    reciprocal = T.cast(exponent_scale(T.uint32(254) - row_scale[0]), "bfloat16")
                    out[row, col] = T.cast(
                        T.cast(fake[col] * reciprocal, "bfloat16"), "float8_e4m3fn"
                    )

        if offset_tensor:

            @T.prim_func
            def main(
                q: T.Tensor((rows, dim), "bfloat16"),
                weights: T.Tensor((rows,), weights_dtype),
                cos: T.Tensor((table, rotary_half), "float32"),
                sin: T.Tensor((table, rotary_half), "float32"),
                offsets: T.Tensor((1,), "int32"),
                out: T.Tensor((rows, dim), "float8_e4m3fn"),
                folded: T.Tensor((rows,), "float32"),
            ):
                body(q, weights, cos, sin, offsets[0], out, folded)
        else:

            @T.prim_func
            def main(
                q: T.Tensor((rows, dim), "bfloat16"),
                weights: T.Tensor((rows,), weights_dtype),
                cos: T.Tensor((table, rotary_half), "float32"),
                sin: T.Tensor((table, rotary_half), "float32"),
                out: T.Tensor((rows, dim), "float8_e4m3fn"),
                folded: T.Tensor((rows,), "float32"),
                offset: T.int32,
            ):
                body(q, weights, cos, sin, offset, out, folded)

        return main

    return build


class MusaFP8LightningIndexQueryKernel(FP8LightningIndexQueryKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def _program(self, heads, log_d, rotary_half, weights_dtype, offset_tensor, slots, ctas_per_sm):
        return index_query(heads, 1 << log_d, rotary_half, weights_dtype, offset_tensor)
