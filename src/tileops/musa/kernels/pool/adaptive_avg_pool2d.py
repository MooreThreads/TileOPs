import tilelang
import tilelang.language as T

from tileops._kernels.pool.adaptive_avg_pool2d import (
    AdaptiveAvgPool2dKernel as _AdaptiveAvgPool2dKernel,
)
from tileops.musa.kernels.pool._base import MusaAdaptivePoolKernel


@tilelang.jit(out_idx=[1], target="musa")
def _global_avg_pool2d(n: int, channels: int, height: int, width: int, dtype: str):
    """Reduce one channel per 16-lane subgroup, with no shared staging."""
    rows, lanes, spatial = 16, 16, height * width
    planes = n * channels

    @T.prim_func
    def main(
        x: T.Tensor((n, channels, height, width), dtype),
        out: T.Tensor((n, channels, 1, 1), dtype),
    ):
        with T.Kernel(T.ceildiv(planes, rows), threads=rows * lanes) as block:
            thread = T.get_thread_binding()
            row = block * rows + thread // lanes
            lane = thread % lanes
            batch = 0 if n == 1 else row // channels
            channel = row if n == 1 else row % channels
            total = T.alloc_local((1,), "float32")
            total[0] = 0.0
            if planes % rows == 0 or row < planes:
                for step in T.unroll(spatial // lanes):
                    column = step * lanes + lane
                    total[0] += T.cast(
                        x[batch, channel, column // width, column % width], "float32"
                    )
                if lane < spatial % lanes:
                    column = spatial // lanes * lanes + lane
                    total[0] += T.cast(
                        x[batch, channel, column // width, column % width], "float32"
                    )
            for hop in T.unroll(4):
                total[0] += T.shfl_xor(total[0], T.int32(lanes // 2) >> hop)
            if lane == 0 and (planes % rows == 0 or row < planes):
                out[batch, channel, 0, 0] = T.cast(total[0] * (1.0 / spatial), dtype)

    return main


class AdaptiveAvgPool2dKernel(MusaAdaptivePoolKernel, _AdaptiveAvgPool2dKernel):
    @staticmethod
    def _build(call, dtype):
        if (call.out_h, call.out_w) == (1, 1) and 16 <= call.h_in * call.w_in <= 4 * 16:
            return _global_avg_pool2d
        return _AdaptiveAvgPool2dKernel._build(call, dtype)

    @property
    def autotune_configs(self):
        if self.kernel is _global_avg_pool2d:
            return None
        return super().autotune_configs

    def _compile(self, cfg):
        if self.kernel is _global_avg_pool2d:
            call = self.call
            return self.kernel(call.n, call.c_in, call.h_in, call.w_in, self.dtype_str)
        return super()._compile(cfg)
