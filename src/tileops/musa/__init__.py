"""The MUSA backend, discovered through the ``tileops.backends`` entry point."""

from __future__ import annotations

import torch

from tileops.backend import (
    register_detector,
    register_device_facts,
    register_kernel_builder,
)
from tileops.backend._protocol import DeviceFacts
from tileops.backend._registry import register_kernel_type
from tileops.musa.compat import install_musa_compat
from tileops.musa.kernels.attention import REGISTRY as ATTENTION_REGISTRY
from tileops.musa.kernels.constants import register_scheduling_limits
from tileops.musa.kernels.convolution import REGISTRY as CONVOLUTION_REGISTRY
from tileops.musa.kernels.elementwise import REGISTRY as ELEMENTWISE_REGISTRY
from tileops.musa.kernels.elementwise import TARGET_BUILDERS as ELEMENTWISE_TARGET_BUILDERS
from tileops.musa.kernels.fft import REGISTRY as FFT_REGISTRY
from tileops.musa.kernels.fft import register_fft_plans
from tileops.musa.kernels.gemm import REGISTRY as GEMM_REGISTRY
from tileops.musa.kernels.linear_attention import REGISTRY as LINEAR_ATTENTION_REGISTRY
from tileops.musa.kernels.mamba import REGISTRY as MAMBA_REGISTRY
from tileops.musa.kernels.moe import REGISTRY as MOE_REGISTRY
from tileops.musa.kernels.norm import REGISTRY as NORM_REGISTRY
from tileops.musa.kernels.pool import REGISTRY as POOL_REGISTRY
from tileops.musa.kernels.quantization import REGISTRY as QUANTIZATION_REGISTRY
from tileops.musa.kernels.reduction import REGISTRY as REDUCTION_REGISTRY
from tileops.musa.kernels.rope import REGISTRY as ROPE_REGISTRY
from tileops.musa.kernels.sampling import REGISTRY as SAMPLING_REGISTRY
from tileops.musa.kernels.sequence_modeling import REGISTRY as SEQUENCE_MODELING_REGISTRY
from tileops.musa.kernels.transform import REGISTRY as TRANSFORM_REGISTRY
from tileops.musa.ops import KERNEL_OP_BUILDERS
from tileops.musa.ops import TARGET_BUILDERS as OP_TARGET_BUILDERS

DEVICE_TYPE = "musa"


def _device_facts(device: torch.device) -> DeviceFacts:
    props = torch.musa.get_device_properties(device)
    return DeviceFacts(
        arch=props.major * 10 + props.minor,
        sm_count=props.multi_processor_count,
        smem_budget=props.shared_memory_per_block_optin,
    )


def _detect(device: torch.device) -> bool:
    return device.type == DEVICE_TYPE


def _native_kernel_types():
    yield from (
        ATTENTION_REGISTRY,
        CONVOLUTION_REGISTRY,
        ELEMENTWISE_REGISTRY,
        FFT_REGISTRY,
        GEMM_REGISTRY,
        LINEAR_ATTENTION_REGISTRY,
        MAMBA_REGISTRY,
        MOE_REGISTRY,
        NORM_REGISTRY,
        POOL_REGISTRY,
        QUANTIZATION_REGISTRY,
        REDUCTION_REGISTRY,
        ROPE_REGISTRY,
        SAMPLING_REGISTRY,
        SEQUENCE_MODELING_REGISTRY,
        TRANSFORM_REGISTRY,
    )


def register() -> None:
    """Register MUSA device facts and its kernel implementations."""
    install_musa_compat()
    register_scheduling_limits()
    register_fft_plans()
    register_detector(DEVICE_TYPE, _detect)
    register_device_facts(DEVICE_TYPE, _device_facts)
    for registry in _native_kernel_types():
        for op, kernels in registry.items():
            for key, kernel in kernels.items():
                register_kernel_type(op, f"{key}_musa", kernel)
    for op, builder in ELEMENTWISE_TARGET_BUILDERS.items():
        register_kernel_builder(op, DEVICE_TYPE, builder)
    for op, builder in KERNEL_OP_BUILDERS.items():
        register_kernel_builder(op, DEVICE_TYPE, builder)
    for op, builder in OP_TARGET_BUILDERS.items():
        register_kernel_builder(op, DEVICE_TYPE, builder, builtin_device=DEVICE_TYPE)


register()
