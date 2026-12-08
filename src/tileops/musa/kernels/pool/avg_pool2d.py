import tilelang
import tilelang.language as T

from tileops._kernels.pool.avg_pool2d import AvgPool2dKernel as _AvgPool2dKernel
from tileops._kernels.pool.common import AvgPoolWindow
from tileops.musa.kernels.pool._base import MusaPoolKernel, musa_pool_program

_PLANE_SHARED_BUDGET = 32 * 1024


@tilelang.jit(out_idx=[1], target="musa")
def _separable_pool2d(window: AvgPoolWindow, dtype: str, stage_input: bool, threads: int):
    planes = window.rows
    height, width = window.size
    out_h, out_w = window.out
    kernel_h, kernel_w = window.kernel
    stride_h, stride_w = window.stride
    pad_h, pad_w = window.pad
    divisor = float(window.divisor)

    @T.prim_func
    def main(
        x: T.Tensor((planes, height, width), dtype),
        y: T.Tensor((planes, out_h, out_w), dtype),
    ):
        with T.Kernel(planes, threads=threads) as plane:
            source = T.alloc_shared((height, width), dtype)
            vertical = T.alloc_shared((out_h, width), "float32")
            if stage_input:
                T.copy(x[plane, :, :], source)
            for oh, iw in T.Parallel(out_h, width):
                top = stride_h * oh - pad_h
                total = T.alloc_var("float32", init=0)
                for kh in T.unroll(kernel_h):
                    ih = top + kh
                    if ih >= 0 and ih < height:
                        if stage_input:
                            total += T.cast(source[ih, iw], "float32")
                        else:
                            total += T.cast(x[plane, ih, iw], "float32")
                vertical[oh, iw] = total
            for oh, ow in T.Parallel(out_h, out_w):
                left = stride_w * ow - pad_w
                total = T.alloc_var("float32", init=0)
                for kw in T.unroll(kernel_w):
                    iw = left + kw
                    if iw >= 0 and iw < width:
                        total += vertical[oh, iw]
                y[plane, oh, ow] = T.cast(total / divisor, dtype)

    return main


class AvgPool2dKernel(MusaPoolKernel, _AvgPool2dKernel):
    _build = staticmethod(musa_pool_program(_AvgPool2dKernel._build))

    def _supports_separable_tile(self):
        window = self.window
        return self.dtype_str in ("float16", "bfloat16") and (
            window.whole_window_divides or window.divisor_override is not None
        )

    def _separable_schedule(self):
        """Select the plane tile when reuse pays for its shared-memory intermediate."""
        window = self.window
        height, width = window.size
        out_h, out_w = window.out
        kernel_h, kernel_w = window.kernel
        vertical_bytes = 4 * out_h * width
        if (
            not self._supports_separable_tile()
            or not window.outputs
            or vertical_bytes > _PLANE_SHARED_BUDGET
            or width * kernel_h + out_w * kernel_w >= out_w * kernel_h * kernel_w
        ):
            return None
        return (
            width % 8 == 0
            and out_h * kernel_h > height
            and vertical_bytes + 2 * height * width <= _PLANE_SHARED_BUDGET
        )

    @property
    def autotune_configs(self):
        if self._separable_schedule() is not None:
            return [self.default_config]
        return super().autotune_configs

    def _compile(self, cfg):
        stage_input = self._separable_schedule()
        if stage_input is not None:
            return _separable_pool2d(self.window, self.dtype_str, stage_input, cfg["threads"])
        return super()._compile(cfg)
