"""Flash Linear Attention forward kernels shipped with vLLM v0.34.0."""

from tileops.musa.vendor.vllm_fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule as fused_recurrent_gated_delta_rule,
)
