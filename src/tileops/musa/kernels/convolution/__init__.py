from dataclasses import replace

from tileops._kernels.convolution.call_spec import Conv1dCall, Conv2dCall, Conv3dCall
from tileops._kernels.convolution.conv1d import Conv1dKernel as _Conv1dKernel
from tileops._kernels.convolution.conv1d import Conv1dPointwiseKernel as _Conv1dPointwiseKernel
from tileops._kernels.convolution.conv2d import Conv2d1x1Kernel as _Conv2d1x1Kernel
from tileops._kernels.convolution.conv2d import Conv2dKernel as _Conv2dKernel
from tileops._kernels.kernel_base import Kernel
from tileops._ops.convolution import Conv1dFwdOp, Conv2dFwdOp, Conv3dFwdOp
from tileops.musa.kernels.convolution._base import (
    MusaConvolutionKernel,
    conv_tile,
    fill_sms,
    pointwise_tile,
)
from tileops.musa.kernels.convolution.conv1d_body import (
    musa_conv1d_kernel,
    musa_conv1d_pointwise_kernel,
    musa_conv1d_unit_stride_kernel,
)
from tileops.musa.kernels.convolution.conv1d_tme import conv1d_unit_stride_forward
from tileops.musa.kernels.convolution.conv2d_body import (
    musa_conv2d_1x1_kernel,
    musa_conv2d_group_kernel,
    musa_conv2d_kernel,
)
from tileops.musa.kernels.convolution.conv3d_body import (
    musa_conv3d_group_kernel,
    musa_conv3d_kernel,
)

_OPS = (Conv1dFwdOp, Conv2dFwdOp, Conv3dFwdOp)


def _portable_build(builder):
    def build(self, call):
        return replace(builder(self, call), target="musa", compile_flags=["-O3", "-DENABLE_BF16"])

    return build


def _conv1d_init(self, call: Conv1dCall, config=None):
    self.call = call
    _Conv1dKernel.__init__(self, call, config)


def _kernels(op_cls):
    types = op_cls.kernel_types
    general = next((key for key, base in types.items() if base.general), None)
    kernels = {}
    for key, base in types.items():
        preferred = {f"{name}_musa" for name in base.preferred_over}
        if general is not None:
            preferred.add(f"{general}_musa" if key != general else general)
        namespace = {"general": False, "preferred_over": frozenset(preferred)}
        if base.__name__ in ("Conv1dKernel", "Conv1dUnitStrideKernel"):
            namespace["default_config"] = fill_sms(base.default_config.fget)
            namespace["__init__"] = _conv1d_init
        elif base.__name__ in (
            "GroupConv1dKernel",
            "DepthwiseConv1dKernel",
            "DepthwiseConv2dKernel",
        ):
            namespace["_build"] = _portable_build(base._build)
        elif base.__name__ == "Conv2dKernel":
            namespace["default_config"] = conv_tile(base.default_config.fget)
        elif base.__name__ == "Conv2d1x1Kernel":
            namespace["default_config"] = pointwise_tile(base.default_config.fget)
        kernels[key] = type(base.__name__, (MusaConvolutionKernel, base), namespace)
    return kernels


REGISTRY = {op.__name__: _kernels(op) for op in _OPS}
REGISTRY["Conv1dFwdOp"]["conv1d"]._builder = staticmethod(musa_conv1d_kernel)


class Conv1dPointwiseKernel(MusaConvolutionKernel, _Conv1dPointwiseKernel):
    general = False
    preferred_over = frozenset({"conv1d_musa"})

    def __init__(self, call: Conv1dCall, config=None):
        super().__init__(call, config)
        self.kernel = musa_conv1d_pointwise_kernel(
            call.n, call.c_in, call.l_in, call.c_out, call.has_bias, self.dtype_str
        )


REGISTRY["Conv1dFwdOp"]["conv1d_pointwise"] = Conv1dPointwiseKernel
REGISTRY["Conv1dFwdOp"]["conv1d_unit_stride"]._builder = staticmethod(
    musa_conv1d_unit_stride_kernel
)
REGISTRY["Conv1dFwdOp"]["conv1d_unit_stride"].forward = conv1d_unit_stride_forward


def _conv2d_geometry(call: Conv2dCall):
    return (
        call.n,
        call.c_in,
        call.h,
        call.w,
        call.c_out,
        call.kernel_h,
        call.kernel_w,
        *call.stride,
        *call.padding,
        *call.dilation,
    )


def _conv2d_init(self, call: Conv2dCall, config=None):
    Kernel.__init__(self, device_index=call.device_index)
    self.dtype = call.dtype
    pad_h_end, pad_w_end = call.padding_end or call.padding
    self.kernel = musa_conv2d_kernel(
        *_conv2d_geometry(call),
        call.has_bias,
        self.dtype_str,
        pad_h_end=pad_h_end,
        pad_w_end=pad_w_end,
    )
    self.init_config(config)


def _conv2d_1x1_init(self, call: Conv2dCall, config=None):
    self.call = call
    _Conv2d1x1Kernel.__init__(self, call, config)
    self.kernel = musa_conv2d_1x1_kernel(
        call.n,
        call.c_in,
        call.h,
        call.w,
        call.c_out,
        *call.stride,
        *call.padding,
        call.has_bias,
        self.dtype_str,
    )


def _conv2d_group_build(self, call: Conv2dCall):
    pad_h_end, pad_w_end = call.padding_end or call.padding
    return musa_conv2d_group_kernel(
        *_conv2d_geometry(call),
        call.has_bias,
        self.dtype_str,
        call.groups,
        call.c_in_g,
        call.c_out_g,
        pad_h_end=pad_h_end,
        pad_w_end=pad_w_end,
    )


REGISTRY["Conv2dFwdOp"]["conv2d"].__init__ = _conv2d_init
REGISTRY["Conv2dFwdOp"]["conv2d_1x1"].__init__ = _conv2d_1x1_init
REGISTRY["Conv2dFwdOp"]["group_conv2d"]._build = _conv2d_group_build


def _conv2d_symmetric_refusal(cls, call):
    return "MUSA serves Conv2d through the generic kernel"


REGISTRY["Conv2dFwdOp"]["conv2d_symmetric"].refusal = classmethod(_conv2d_symmetric_refusal)


def _conv3d_geometry(call: Conv3dCall):
    return (
        call.n,
        call.c_in,
        call.d,
        call.h,
        call.w,
        call.c_out,
        call.kernel_d,
        call.kernel_h,
        call.kernel_w,
        *call.stride,
        *call.padding,
        *call.dilation,
    )


def _conv3d_build(self, call: Conv3dCall):
    pad_d_end, pad_h_end, pad_w_end = call.padding_end or call.padding
    return musa_conv3d_kernel(
        *_conv3d_geometry(call),
        call.has_bias,
        self.dtype_str,
        pad_d_end=pad_d_end,
        pad_h_end=pad_h_end,
        pad_w_end=pad_w_end,
    )


def _conv3d_group_build(self, call: Conv3dCall):
    pad_d_end, pad_h_end, pad_w_end = call.padding_end or call.padding
    return musa_conv3d_group_kernel(
        *_conv3d_geometry(call),
        call.has_bias,
        self.dtype_str,
        call.groups,
        call.c_in_g,
        call.c_out_g,
        pad_d_end=pad_d_end,
        pad_h_end=pad_h_end,
        pad_w_end=pad_w_end,
    )


def _conv3d_ndhwc_refusal(cls, call):
    return "MUSA serves Conv3d through the generic kernel"


REGISTRY["Conv3dFwdOp"]["conv3d"]._build = _conv3d_build
REGISTRY["Conv3dFwdOp"]["group_conv3d"]._build = _conv3d_group_build
REGISTRY["Conv3dFwdOp"]["conv3d_ndhwc"].refusal = classmethod(_conv3d_ndhwc_refusal)
