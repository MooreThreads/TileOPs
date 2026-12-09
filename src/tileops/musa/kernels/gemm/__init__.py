from tileops._ops.gemm import (
    BMMFP8FwdOp,
    BMMFwdOp,
    BMMW8A16FwdOp,
    GEMMFP8FwdOp,
    GEMMFwdOp,
    GEMMINT8W8A8FwdOp,
    GEMMW4A8FwdOp,
    GEMMW4A16FwdOp,
    GroupedGEMMFwdOp,
)
from tileops.musa.kernels.elementwise.activations import SiLUAndMulFwdKernel
from tileops.musa.kernels.gemm.bmm import (
    MusaBMMFP8Kernel,
    MusaBMMFP8TransposeKernel,
    MusaBMMKernel,
)
from tileops.musa.kernels.gemm.fp8 import (
    MusaGEMMFP8BlockScaleKernel,
    MusaGEMMFP8TensorScaleKernel,
)
from tileops.musa.kernels.gemm.grouped import MusaGroupedGEMMKernel
from tileops.musa.kernels.gemm.int8 import MusaGEMMINT8W8A8Kernel
from tileops.musa.kernels.gemm.mp31 import Mp31GemmKernel
from tileops.musa.kernels.gemm.w4a8 import MusaGEMMW4A8Kernel, MusaW4A8RepackKernel
from tileops.musa.kernels.gemm.w4a16 import GEMMW4A16Kernel, MusaW4A16RepackKernel
from tileops.musa.kernels.gemm.w8a16 import MusaBMMW8A16Kernel

__all__ = ["REGISTRY"]

REGISTRY = {
    "BMMFP8FwdOp": {
        "bmm_fp8": MusaBMMFP8Kernel,
        "bmm_fp8_transpose": MusaBMMFP8TransposeKernel,
    },
    "BMMFwdOp": {"bmm": MusaBMMKernel},
    "BMMW8A16FwdOp": {"bmm_w8a16": MusaBMMW8A16Kernel},
    "GEMMFP8FwdOp": {
        "gemm_fp8_block_scale": MusaGEMMFP8BlockScaleKernel,
        "gemm_fp8_tensor_scale": MusaGEMMFP8TensorScaleKernel,
    },
    "GEMMFwdOp": {"gemm_cp_async": Mp31GemmKernel, "silu_and_mul": SiLUAndMulFwdKernel},
    "GEMMINT8W8A8FwdOp": {"gemm_int8_w8a8_simple": MusaGEMMINT8W8A8Kernel},
    "GEMMW4A16FwdOp": {
        "gemm_w4a16_mma": GEMMW4A16Kernel,
        "w4a16_repack": MusaW4A16RepackKernel,
    },
    "GEMMW4A8FwdOp": {
        "gemm_w4a8": MusaGEMMW4A8Kernel,
        "w4a8_repack": MusaW4A8RepackKernel,
    },
    "GroupedGEMMFwdOp": {"grouped_gemm": MusaGroupedGEMMKernel},
}
