"""Module routes for the vendored vLLM benchmarks on MUSA."""

from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace

_MODULES = {
    "vllm.model_executor.kernels.mhc.tilelang": "vllm_mhc",
    "vllm.model_executor.kernels.mhc.tilelang_kernels": "vllm_mhc",
    "vllm.model_executor.layers.activation": "vllm_musa_activation",
    "vllm.model_executor.layers.fused_moe.activation": "vllm_moe_experts",
    "vllm.model_executor.layers.fused_moe.config": "vllm_moe_experts",
    "vllm.model_executor.layers.fused_moe.fused_moe": "vllm_moe_experts",
    "vllm.model_executor.layers.fused_moe.moe_permute_unpermute": "vllm_moe_permute",
    "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router": "vllm_musa_router",
    "vllm.model_executor.layers.fused_moe.router.fused_topk_router": "vllm_musa_router",
    "vllm.model_executor.layers.layernorm": "vllm_layernorm",
    "vllm.model_executor.layers.mamba.ops.causal_conv1d": "vllm_causal_conv1d",
    "vllm.model_executor.layers.mamba.ops.mamba_ssm": "vllm_ssd.mamba_ssm",
    "vllm.model_executor.layers.mamba.ops.ssd_bmm": "vllm_ssd.ssd_bmm",
    "vllm.model_executor.layers.mamba.ops.ssd_chunk_scan": "vllm_ssd.ssd_chunk_scan",
    "vllm.model_executor.layers.mamba.ops.ssd_chunk_state": "vllm_ssd.ssd_chunk_state",
    "vllm.model_executor.layers.mamba.ops.ssd_combined": "vllm_ssd.ssd_combined",
    "vllm.model_executor.layers.mamba.ops.ssd_state_passing": "vllm_ssd.ssd_state_passing",
    "vllm.model_executor.layers.quantization.utils.fp8_utils": "vllm_fp8",
    "vllm.model_executor.layers.quantization.utils.int8_utils": "vllm_int8",
    "vllm.model_executor.layers.rotary_embedding": "vllm_mrope",
    "vllm.model_executor.models.utils": "vllm_multimodal",
    "vllm.models.kimi_k3.nvidia.ops.third_party.kda": "vllm_fla.kimi_kda",
    "vllm.third_party.flash_linear_attention.ops": "vllm_fla",
    "vllm.third_party.flash_linear_attention.ops.chunk": "vllm_fla.chunk",
    "vllm.third_party.flash_linear_attention.ops.fused_recurrent": "vllm_fla.fused_recurrent",
    "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating": "vllm_fla.fused_sigmoid_gating",
    "vllm.third_party.flash_linear_attention.ops.kda": "vllm_fla.kda",
    "vllm.third_party.flash_linear_attention.ops.layernorm_guard": "vllm_fla.layernorm_guard",
    "vllm.utils.deep_gemm": "vllm_fp8",
    "vllm.v1.sample.ops.topk_topp_sampler": "vllm_topk_topp",
    "vllm.v1.worker.gpu.sample.gumbel": "vllm_gumbel",
    "vllm.v1.worker.gpu.sample.min_p": "vllm_min_p",
    "vllm.v1.worker.gpu.spec_decode.draft_logits": "vllm_draft_logits",
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils": "vllm_rejection",
}

_LAYER_CONFIG = SimpleNamespace(VllmConfig=object, set_current_vllm_config=nullcontext)
_CUSTOM_OPS = {
    "concat_and_cache_mla": "vllm_musa_cache",
    "concat_and_cache_mla_rope_fused": "vllm_musa_cache",
    "cp_gather_cache": "vllm_cache_gather",
    "fused_add_rms_norm": "vllm_musa_layernorm",
    "gather_and_maybe_dequant_cache": "vllm_cache_gather",
    "grouped_topk": "vllm_moe_router",
    "merge_attn_states": "vllm_attention",
    "moe_align_block_size": "vllm_moe_align",
    "reshape_and_cache_flash": "vllm_musa_cache",
    "rms_norm": "vllm_musa_layernorm",
    "rms_norm_dynamic_per_token_quant": "vllm_musa_layernorm",
    "rotary_embedding": "vllm_musa_rotary",
    "scaled_int8_quant": "vllm_musa_int8",
}


def vendor_module(module: str):
    if module == "vllm.config":
        return _LAYER_CONFIG
    if module == "vllm._flashkda_C":
        flashkda = import_module(".vllm_flashkda", __package__)
        flashkda.register()
        return flashkda
    if module in _MODULES:
        return import_module(f".{_MODULES[module]}", __package__)
    return None


def vendor_custom_op(name: str):
    if name == "cutlass_scaled_mm":
        return import_module(".vllm_scaled_mm", __package__).scaled_mm
    if name in _CUSTOM_OPS:
        module = import_module(f".{_CUSTOM_OPS[name]}", __package__)
        if name == "rms_norm_dynamic_per_token_quant":
            module.register_quant_op()
        return getattr(module, name)
    return None
