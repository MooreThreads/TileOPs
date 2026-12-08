import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.norm._config import rms_scale


@tilelang.jit(out_idx=[2], target="musa")
def rms_norm_warp_row(rows, cols, eps, dtype, has_weight, zero_centered):
    items = cols // WARP_LANES

    @T.prim_func
    def main(
        x: T.Tensor((rows, cols), dtype),
        weight: T.Tensor((cols if has_weight else 1,), dtype),
        out: T.Tensor((rows, cols), dtype),
    ):
        with T.Kernel(rows, threads=WARP_LANES) as row:
            column = T.get_thread_binding() * items
            held = T.alloc_local((items,), dtype)
            scale = T.alloc_local((items,), dtype)
            result = T.alloc_local((items,), dtype)
            total = T.alloc_local((1,), "float32")
            for item in T.vectorized(items):
                held[item] = x[row, column + item]
                if has_weight:
                    scale[item] = weight[column + item]
            total[0] = 0.0
            for item in T.unroll(items):
                value = T.cast(held[item], "float32")
                total[0] += value * value
            for step in T.unroll(WARP_SHUFFLE_STAGES):
                total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> step)
            inv = T.rsqrt(total[0] * (1.0 / cols) + eps)
            for item in T.unroll(items):
                normalized = T.cast(held[item], "float32") * inv
                if has_weight:
                    result[item] = T.cast(
                        normalized * rms_scale(T.cast(scale[item], "float32"), zero_centered),
                        dtype,
                    )
                else:
                    result[item] = T.cast(normalized, dtype)
            for item in T.vectorized(items):
                out[row, column + item] = result[item]

    return main
