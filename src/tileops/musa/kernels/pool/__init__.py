import math
from dataclasses import replace

from tileops._kernels.constants import WARP_LANES
from tileops._kernels.pool.adaptive_max_pool2d import (
    AdaptiveMaxPool2dKernel as _AdaptiveMaxPool2dKernel,
)
from tileops._kernels.pool.adaptive_max_pool2d import (
    AdaptiveMaxPool2dRegisterKernel as _AdaptiveMaxPool2dRegisterKernel,
)
from tileops._kernels.pool.adaptive_max_pool2d import (
    AdaptiveMaxPool2dWithIndicesKernel as _AdaptiveMaxPool2dWithIndicesKernel,
)
from tileops._kernels.pool.avg_pool1d_register import (
    AvgPool1dRegisterKernel as _AvgPool1dRegisterKernel,
)
from tileops._kernels.pool.avg_pool2d_register import (
    AvgPool2dRegisterKernel as _AvgPool2dRegisterKernel,
)
from tileops._kernels.pool.avg_pool3d import AvgPool3dKernel as _AvgPool3dKernel
from tileops._kernels.pool.common import shaped
from tileops._kernels.pool.max_pool2d import MaxPool2dKernel as _MaxPool2dKernel
from tileops._kernels.pool.max_pool2d_register import (
    MaxPool2dIndicesRegisterKernel as _MaxPool2dIndicesRegisterKernel,
)
from tileops._kernels.pool.max_pool2d_register import (
    MaxPool2dRegisterKernel as _MaxPool2dRegisterKernel,
)
from tileops._kernels.pool.max_pool3d import MaxPool3dKernel as _MaxPool3dKernel
from tileops._kernels.pool.max_pool3d import (
    MaxPool3dWithIndicesKernel as _MaxPool3dWithIndicesKernel,
)
from tileops._kernels.pool.mean_pooling import MeanPoolingFwdKernel as _MeanPoolingFwdKernel
from tileops.musa.kernels.pool._base import (
    MusaAdaptivePoolKernel,
    MusaPoolKernel,
    musa_pool_program,
)
from tileops.musa.kernels.pool.adaptive_avg_pool2d import AdaptiveAvgPool2dKernel
from tileops.musa.kernels.pool.adaptive_max_pool2d_indices import compile_global_argmax
from tileops.musa.kernels.pool.avg_pool1d import AvgPool1dKernel as _AvgPool1dKernel
from tileops.musa.kernels.pool.avg_pool2d import AvgPool2dKernel
from tileops.musa.kernels.pool.avg_pool3d import row_avg_pool3d
from tileops.musa.kernels.pool.max_pool1d import MaxPool1dKernel, MaxPool1dWithIndicesKernel
from tileops.musa.kernels.pool.max_pool2d_body import (
    musa_max_pool2d_kernel,
    musa_max_pool2d_stem,
    musa_max_pool2d_window_pairs,
)
from tileops.musa.kernels.pool.max_pool2d_indices import MaxPool2dWithIndicesKernel
from tileops.musa.kernels.pool.max_pool3d import packed_max_pool3d, packed_max_pool3d_depth_pairs
from tileops.musa.kernels.pool.max_pool3d_indices import packed_max_pool3d_indices


class AdaptiveMaxPool2dKernel(MusaAdaptivePoolKernel, _AdaptiveMaxPool2dKernel):
    pass


class AdaptiveMaxPool2dRegisterKernel(MusaAdaptivePoolKernel, _AdaptiveMaxPool2dRegisterKernel):
    preferred_over = frozenset({"adaptive_max_pool2d_kernel_musa"})


class AdaptiveMaxPool2dWithIndicesKernel(
    MusaAdaptivePoolKernel, _AdaptiveMaxPool2dWithIndicesKernel
):
    def _compile(self, cfg):
        program = compile_global_argmax(self)
        return program if program is not None else super()._compile(cfg)


class AvgPool1dKernel(MusaPoolKernel, _AvgPool1dKernel):
    pass


class AvgPool1dRegisterKernel(MusaPoolKernel, _AvgPool1dRegisterKernel):
    preferred_over = frozenset({"avg_pool1d_kernel_musa"})


class AvgPool2dRegisterKernel(MusaPoolKernel, _AvgPool2dRegisterKernel):
    preferred_over = frozenset({"avg_pool2d_kernel_musa"})

    @staticmethod
    def _build(spec, dtype):
        program = _AvgPool2dRegisterKernel._build(spec, dtype)
        return replace(program, compile_flags=["-fno-reciprocal-math"])


class AvgPool3dKernel(MusaPoolKernel, _AvgPool3dKernel):
    _build = staticmethod(musa_pool_program(_AvgPool3dKernel._build))

    def _compile(self, cfg):
        window = self.window
        if (
            not window.window_inside
            and (window.whole_window_divides or window.divisor_override is not None)
            and 0 < window.out[2] <= WARP_LANES
            and math.prod(window.kernel) <= WARP_LANES
        ):
            return row_avg_pool3d(window, self.dtype_str)
        return super()._compile(cfg)


class MaxPool2dKernel(MusaPoolKernel, _MaxPool2dKernel):
    _build = staticmethod(musa_max_pool2d_kernel)

    def forward(self, x):
        self._require_devices(x=x)
        alignment = 16 // x.element_size()
        call = self.call
        program = self.program(self._compile, x.storage_offset() % alignment == 0)
        out = program(x.reshape(call.n * call.c_in, *call.size))
        return out.view(call.n, call.c_in, *self.out)

    def _compile(self, cfg, aligned=True):
        call = self.call
        h_in, w_in = call.size
        if aligned and call.dilation == (1, 1) and not call.ceil_mode:
            if (
                call.window == call.stride == (2, 2)
                and call.pad == (0, 0)
                and h_in % 2 == 0
                and w_in % 4 == 0
            ):
                return musa_max_pool2d_window_pairs(call.n * call.c_in, h_in, w_in, self.dtype_str)
            if (
                call.window == (3, 3)
                and call.stride == (2, 2)
                and call.pad == (1, 1)
                and w_in <= WARP_LANES * 4
                and (self.dtype_str != "float32" or w_in % 4 == 0)
            ):
                return musa_max_pool2d_stem(call.n * call.c_in, h_in, w_in, self.dtype_str)
        return self.kernel(**cfg, aligned=aligned)

    @property
    def autotune_configs(self):
        return [self.default_config]

    @property
    def default_config(self):
        """The shared tile, or one output a thread where the tile does not divide.

        A tile wider or taller than the plane divides is padded with outputs past the
        edge, and every thread then pays for them: the row band it reads is clamped and
        each store is guarded. ``alexnet-ceil`` (27x27 out, 3x3 window, stride 2) is
        0.026 ms one output a thread against 0.049 ms at the shared 4x2 tile; the
        56x56 planes that the tile does divide keep the 4x2 reuse at 0.202 ms against
        0.255 ms. An extent of 1 output is the same rule: the tile is ragged there.
        """
        cfg = super().default_config
        out_h, out_w = self.out
        if out_h % cfg["tile_h"] or out_w % cfg["tile_w"]:
            cfg = {**cfg, "tile_h": 1, "tile_w": 1}
        return cfg


class MaxPool2dRegisterKernel(MusaPoolKernel, _MaxPool2dRegisterKernel):
    preferred_over = frozenset({"max_pool2d_kernel_musa"})


class MaxPool2dIndicesRegisterKernel(MusaPoolKernel, _MaxPool2dIndicesRegisterKernel):
    preferred_over = frozenset({"max_pool2d_with_indices_kernel_musa"})


class _MusaMaxPool3dKernel(MusaPoolKernel):
    @property
    def _uses_packed_windows(self):
        call = self.call
        _, height, width = call.size
        return (
            call.window == call.stride == (1, 2, 2)
            and call.pad == (0, 0, 0)
            and call.dilation[1:] == (1, 1)
            and height % 2 == 0
            and width % 4 == 0
            and self.dtype_str in self._packed_dtypes
        )

    def _compile_packed(self, _cfg):
        call = self.call
        return self._packed_kernel(call.n * call.c_in, *call.size, self.dtype_str)

    def forward(self, x):
        if self._uses_packed_windows and x.storage_offset() % 4 == 0:
            self._require_devices(x=x)
            call = self.call
            program = self.program(self._compile_packed)
            result = program(x.reshape(call.n * call.c_in, *call.size))
            return shaped(result, (call.n, call.c_in, *self.out))
        return super().forward(x)


class MaxPool3dKernel(_MusaMaxPool3dKernel, _MaxPool3dKernel):
    _build = staticmethod(musa_pool_program(_MaxPool3dKernel._build))
    _packed_kernel = staticmethod(packed_max_pool3d)
    _packed_dtypes = ("float16", "bfloat16")

    def _compile_depth_pairs(self, _cfg):
        call = self.call
        return packed_max_pool3d_depth_pairs(call.n * call.c_in, *call.size, self.dtype_str)

    def forward(self, x):
        call = self.call
        depth, height, width = call.size
        if (
            self.dtype_str == "float16"
            and call.window == call.stride == (2, 2, 2)
            and call.pad == (0, 0, 0)
            and call.dilation == (1, 1, 1)
            and not call.ceil_mode
            and depth % 2 == height % 2 == width % 4 == 0
            and x.is_contiguous()
            and x.storage_offset() % 4 == 0
        ):
            self._require_devices(x=x)
            program = self.program(self._compile_depth_pairs)
            result = program(x.view(call.n * call.c_in, *call.size))
            return shaped(result, (call.n, call.c_in, *self.out))
        return super().forward(x)


class MaxPool3dWithIndicesKernel(_MusaMaxPool3dKernel, _MaxPool3dWithIndicesKernel):
    _build = staticmethod(musa_pool_program(_MaxPool3dWithIndicesKernel._build))
    _packed_kernel = staticmethod(packed_max_pool3d_indices)
    _packed_dtypes = ("float16", "bfloat16", "float32")


class MeanPoolingFwdKernel(MusaPoolKernel, _MeanPoolingFwdKernel):
    pass


REGISTRY = {
    "AdaptiveAvgPool2dFwdOp": {
        "adaptive_avg_pool2d_kernel": AdaptiveAvgPool2dKernel,
    },
    "AdaptiveMaxPool2dFwdOp": {
        "adaptive_max_pool2d_kernel": AdaptiveMaxPool2dKernel,
        "adaptive_max_pool2d_register": AdaptiveMaxPool2dRegisterKernel,
    },
    "AdaptiveMaxPool2dIndicesFwdOp": {
        "adaptive_max_pool2d_with_indices_kernel": AdaptiveMaxPool2dWithIndicesKernel,
    },
    "AvgPool1dFwdOp": {
        "avg_pool1d_kernel": AvgPool1dKernel,
        "avg_pool1d_register": AvgPool1dRegisterKernel,
    },
    "AvgPool2dFwdOp": {
        "avg_pool2d_kernel": AvgPool2dKernel,
        "avg_pool2d_register": AvgPool2dRegisterKernel,
    },
    "AvgPool3dFwdOp": {
        "avg_pool3d_kernel": AvgPool3dKernel,
    },
    "MaxPool1dFwdOp": {
        "max_pool1d_kernel": MaxPool1dKernel,
    },
    "MaxPool1dIndicesFwdOp": {
        "max_pool1d_with_indices_kernel": MaxPool1dWithIndicesKernel,
    },
    "MaxPool2dFwdOp": {
        "max_pool2d_kernel": MaxPool2dKernel,
    },
    "MaxPool2dIndicesFwdOp": {
        "max_pool2d_with_indices_kernel": MaxPool2dWithIndicesKernel,
    },
    "MaxPool3dFwdOp": {
        "max_pool3d_kernel": MaxPool3dKernel,
    },
    "MaxPool3dIndicesFwdOp": {
        "max_pool3d_with_indices_kernel": MaxPool3dWithIndicesKernel,
    },
    "MeanPoolingFwdOp": {
        "mean_pooling_fwd_kernel": MeanPoolingFwdKernel,
    },
}
