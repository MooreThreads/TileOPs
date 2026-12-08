"""MUSA elementwise kernels and the ops they serve."""

import math

from tileops.musa.kernels.elementwise.activations import (
    ELUFwdKernel,
    GELUAndMulFwdKernel,
    GELUFwdKernel,
    GELUTanhAndMulFwdKernel,
    GELUTanhFwdKernel,
    HardsigmoidFwdKernel,
    HardswishFwdKernel,
    HardtanhFwdKernel,
    LeakyReLUFwdKernel,
    MishFwdKernel,
    ReLUFwdKernel,
    SELUFwdKernel,
    SigmoidFwdKernel,
    SiLUAndMulFwdKernel,
    SoftplusFwdKernel,
    TanhFwdKernel,
)
from tileops.musa.kernels.elementwise.alibi import (
    AlibiFwdKernel,
)
from tileops.musa.kernels.elementwise.arithmetic import (
    AddFwdKernel,
    DivFwdKernel,
    DivTruncFwdKernel,
    FloorDivideFwdKernel,
    LerpFwdKernel,
    LerpTensorFwdKernel,
    MaximumFwdKernel,
    MinimumFwdKernel,
    MulFwdKernel,
    PowFwdKernel,
    RemainderFwdKernel,
    SubFwdKernel,
)
from tileops.musa.kernels.elementwise.bitwise import (
    BitwiseAndBoolStorageFwdKernel,
    BitwiseAndFwdKernel,
    BitwiseNotFwdKernel,
    BitwiseOrBoolStorageFwdKernel,
    BitwiseOrFwdKernel,
    BitwiseXorBoolStorageFwdKernel,
    BitwiseXorFwdKernel,
)
from tileops.musa.kernels.elementwise.clamp import (
    ClampFwdKernel,
    ClampTensorFwdKernel,
)
from tileops.musa.kernels.elementwise.comparison import (
    AlwaysFalseFwdKernel,
    AlwaysTrueFwdKernel,
    EqBoolStorageFwdKernel,
    EqFwdKernel,
    GeBoolStorageFwdKernel,
    GeFwdKernel,
    GtBoolStorageFwdKernel,
    GtFwdKernel,
    IsfiniteFwdKernel,
    IsinfFwdKernel,
    IsnanFwdKernel,
    LeBoolStorageFwdKernel,
    LeFwdKernel,
    LtBoolStorageFwdKernel,
    LtFwdKernel,
    NeBoolStorageFwdKernel,
    NeFwdKernel,
)
from tileops.musa.kernels.elementwise.dropout import (
    DropoutKernel,
)
from tileops.musa.kernels.elementwise.logical import (
    LogicalAndBoolStorageFwdKernel,
    LogicalAndFwdKernel,
    LogicalNotBoolStorageFwdKernel,
    LogicalNotFwdKernel,
    LogicalOrBoolStorageFwdKernel,
    LogicalOrFwdKernel,
)
from tileops.musa.kernels.elementwise.masked_fill import (
    MaskedFillFwdKernel,
    MaskedFillTensorValueFwdKernel,
)
from tileops.musa.kernels.elementwise.math_unary import (
    AbsFwdKernel,
    AbsIntFwdKernel,
    CeilFwdKernel,
    CosFwdKernel,
    ErfFwdKernel,
    ExpFwdKernel,
    Expm1FwdKernel,
    FloorFwdKernel,
    IntIdentityFwdKernel,
    Log1pFwdKernel,
    LogFwdKernel,
    NegFwdKernel,
    NegIntFwdKernel,
    ReciprocalFwdKernel,
    RoundDecimalsFwdKernel,
    RoundFwdKernel,
    RsqrtFwdKernel,
    SignFwdKernel,
    SignIntFwdKernel,
    SinFwdKernel,
    SqrtFwdKernel,
    TruncFwdKernel,
)
from tileops.musa.kernels.elementwise.nan_to_num import (
    NanToNumFwdKernel,
)
from tileops.musa.kernels.elementwise.prelu import (
    PReLUFwdKernel,
)
from tileops.musa.kernels.elementwise.silu import SiLUFwdKernel
from tileops.musa.kernels.elementwise.sinusoidal import (
    SinusoidalFwdKernel,
)
from tileops.musa.kernels.elementwise.where import (
    WhereFwdKernel,
)
from tileops.musa.kernels.indexing import (
    MusaConcatKernel,
    MusaEmbeddingKernel,
    MusaMaskedScatterKernel,
)

REGISTRY = {
    "AbsFwdOp": {
        "abs": AbsFwdKernel,
        "abs_int": AbsIntFwdKernel,
    },
    "AddFwdOp": {
        "add": AddFwdKernel,
    },
    "AlibiFwdOp": {
        "alibi": AlibiFwdKernel,
    },
    "BitwiseAndFwdOp": {
        "bitwise_and": BitwiseAndFwdKernel,
        "bitwise_and_bool": BitwiseAndBoolStorageFwdKernel,
    },
    "BitwiseNotFwdOp": {
        "bitwise_not": BitwiseNotFwdKernel,
    },
    "BitwiseOrFwdOp": {
        "bitwise_or": BitwiseOrFwdKernel,
        "bitwise_or_bool": BitwiseOrBoolStorageFwdKernel,
    },
    "BitwiseXorFwdOp": {
        "bitwise_xor": BitwiseXorFwdKernel,
        "bitwise_xor_bool": BitwiseXorBoolStorageFwdKernel,
    },
    "CeilFwdOp": {
        "ceil": CeilFwdKernel,
        "ceil_int": IntIdentityFwdKernel,
    },
    "ClampFwdOp": {
        "clamp": ClampFwdKernel,
        "clamp_tensor": ClampTensorFwdKernel,
    },
    "ConcatFwdOp": {
        "concat": MusaConcatKernel,
    },
    "CosFwdOp": {
        "cos": CosFwdKernel,
    },
    "DivFwdOp": {
        "div": DivFwdKernel,
        "div_trunc": DivTruncFwdKernel,
        "floor_divide": FloorDivideFwdKernel,
    },
    "DropoutFwdOp": {
        "dropout": DropoutKernel,
    },
    "ELUFwdOp": {
        "elu": ELUFwdKernel,
    },
    "EmbeddingFwdOp": {
        "embedding": MusaEmbeddingKernel,
    },
    "EqFwdOp": {
        "eq": EqFwdKernel,
        "eq_bool": EqBoolStorageFwdKernel,
    },
    "ErfFwdOp": {
        "erf": ErfFwdKernel,
    },
    "ExpFwdOp": {
        "exp": ExpFwdKernel,
    },
    "Expm1FwdOp": {
        "expm1": Expm1FwdKernel,
    },
    "FloorDivideFwdOp": {
        "floor_divide": FloorDivideFwdKernel,
    },
    "FloorFwdOp": {
        "floor": FloorFwdKernel,
        "floor_int": IntIdentityFwdKernel,
    },
    "GELUAndMulFwdOp": {
        "gelu_and_mul": GELUAndMulFwdKernel,
        "gelu_tanh_and_mul": GELUTanhAndMulFwdKernel,
    },
    "GELUFwdOp": {
        "gelu": GELUFwdKernel,
        "gelu_tanh": GELUTanhFwdKernel,
    },
    "GeFwdOp": {
        "ge": GeFwdKernel,
        "ge_bool": GeBoolStorageFwdKernel,
    },
    "GtFwdOp": {
        "gt": GtFwdKernel,
        "gt_bool": GtBoolStorageFwdKernel,
    },
    "HardsigmoidFwdOp": {
        "hardsigmoid": HardsigmoidFwdKernel,
    },
    "HardswishFwdOp": {
        "hardswish": HardswishFwdKernel,
    },
    "HardtanhFwdOp": {
        "hardtanh": HardtanhFwdKernel,
    },
    "IsfiniteFwdOp": {
        "isfinite": IsfiniteFwdKernel,
        "isfinite_exact": AlwaysTrueFwdKernel,
    },
    "IsinfFwdOp": {
        "isinf": IsinfFwdKernel,
        "isinf_exact": AlwaysFalseFwdKernel,
    },
    "IsnanFwdOp": {
        "isnan": IsnanFwdKernel,
        "isnan_exact": AlwaysFalseFwdKernel,
    },
    "LeFwdOp": {
        "le": LeFwdKernel,
        "le_bool": LeBoolStorageFwdKernel,
    },
    "LeakyReLUFwdOp": {
        "leaky_relu": LeakyReLUFwdKernel,
    },
    "LerpFwdOp": {
        "lerp": LerpFwdKernel,
        "lerp_tensor": LerpTensorFwdKernel,
    },
    "Log1pFwdOp": {
        "log1p": Log1pFwdKernel,
    },
    "LogFwdOp": {
        "log": LogFwdKernel,
    },
    "LogicalAndFwdOp": {
        "logical_and": LogicalAndFwdKernel,
        "logical_and_bool": LogicalAndBoolStorageFwdKernel,
    },
    "LogicalNotFwdOp": {
        "logical_not": LogicalNotFwdKernel,
        "logical_not_bool": LogicalNotBoolStorageFwdKernel,
    },
    "LogicalOrFwdOp": {
        "logical_or": LogicalOrFwdKernel,
        "logical_or_bool": LogicalOrBoolStorageFwdKernel,
    },
    "LtFwdOp": {
        "lt": LtFwdKernel,
        "lt_bool": LtBoolStorageFwdKernel,
    },
    "MaskedFillFwdOp": {
        "masked_fill": MaskedFillFwdKernel,
        "masked_fill_tensor_value": MaskedFillTensorValueFwdKernel,
    },
    "MaskedScatterFwdOp": {
        "masked_scatter": MusaMaskedScatterKernel,
    },
    "MaximumFwdOp": {
        "maximum": MaximumFwdKernel,
    },
    "MinimumFwdOp": {
        "minimum": MinimumFwdKernel,
    },
    "MishFwdOp": {
        "mish": MishFwdKernel,
    },
    "MulFwdOp": {
        "mul": MulFwdKernel,
    },
    "NanToNumFwdOp": {
        "nan_to_num": NanToNumFwdKernel,
    },
    "NeFwdOp": {
        "ne": NeFwdKernel,
        "ne_bool": NeBoolStorageFwdKernel,
    },
    "NegFwdOp": {
        "neg": NegFwdKernel,
        "neg_int": NegIntFwdKernel,
    },
    "PReLUFwdOp": {
        "prelu": PReLUFwdKernel,
    },
    "PowFwdOp": {
        "pow": PowFwdKernel,
    },
    "ReLUFwdOp": {
        "relu": ReLUFwdKernel,
    },
    "ReciprocalFwdOp": {
        "reciprocal": ReciprocalFwdKernel,
    },
    "RemainderFwdOp": {
        "remainder": RemainderFwdKernel,
    },
    "RoundFwdOp": {
        "round": RoundFwdKernel,
        "round_int": IntIdentityFwdKernel,
        "round_decimals": RoundDecimalsFwdKernel,
    },
    "RsqrtFwdOp": {
        "rsqrt": RsqrtFwdKernel,
    },
    "SELUFwdOp": {
        "selu": SELUFwdKernel,
    },
    "SiLUAndMulFwdOp": {
        "silu_and_mul": SiLUAndMulFwdKernel,
    },
    "SiLUFwdOp": {
        "silu": SiLUFwdKernel,
    },
    "SigmoidFwdOp": {
        "sigmoid": SigmoidFwdKernel,
    },
    "SignFwdOp": {
        "sign": SignFwdKernel,
        "sign_int": SignIntFwdKernel,
    },
    "SinFwdOp": {
        "sin": SinFwdKernel,
    },
    "SinusoidalFwdOp": {
        "sinusoidal": SinusoidalFwdKernel,
    },
    "SoftplusFwdOp": {
        "softplus": SoftplusFwdKernel,
    },
    "SqrtFwdOp": {
        "sqrt": SqrtFwdKernel,
    },
    "SubFwdOp": {
        "sub": SubFwdKernel,
    },
    "TanhFwdOp": {
        "tanh": TanhFwdKernel,
    },
    "TruncFwdOp": {
        "trunc": TruncFwdKernel,
        "trunc_int": IntIdentityFwdKernel,
    },
    "WhereFwdOp": {
        "where": WhereFwdKernel,
    },
}


def _build_add(input, other, *, alpha=1):
    return AddFwdKernel(input.shape, other.shape, input.dtype, alpha=alpha)


def _build_sub(input, other, *, alpha=1):
    return SubFwdKernel(input.shape, other.shape, input.dtype, alpha=alpha)


def _build_abs(input):
    if input.dtype.is_floating_point:
        return AbsFwdKernel(math.prod(input.shape), input.dtype)
    return AbsIntFwdKernel()


TARGET_BUILDERS = {
    "AddFwdOp": _build_add,
    "SubFwdOp": _build_sub,
    "AbsFwdOp": _build_abs,
}
