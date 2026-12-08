"""Bound the eager reference's FP4 decode temporaries for large MUSA MoE weights."""

import torch

from workloads.moe import ref_moe_grouped_gemm
from workloads.quantization.quantize import unpack_e2m1

_OPERATOR = "MoEGroupedGEMMMXFP4FwdOp"
_INDEX_BYTES_PER_PACKED_BYTE = 2 * 8
_LARGE_INDEX_BYTES = 32 << 30
_SLAB_INDEX_BYTES = 256 << 20


def _dequantize_weights(packed, scale):
    packed_k = packed.shape[-1]
    rows_per_slab = max(1, _SLAB_INDEX_BYTES // (packed_k * _INDEX_BYTES_PER_PACKED_BYTE))
    packed_rows = packed.flatten(0, 1)
    scale_rows = scale.flatten(0, 1)
    dequantized = torch.empty(
        (packed_rows.size(0), 2 * packed_k), dtype=torch.float32, device=packed.device
    )
    for start in range(0, packed_rows.size(0), rows_per_slab):
        slab = slice(start, start + rows_per_slab)
        values = unpack_e2m1(packed_rows[slab])
        scales = scale_rows[slab].float().repeat_interleave(32, dim=-1)
        dequantized[slab] = values * scales
    return dequantized.view(*packed.shape[:-1], 2 * packed_k)


def _bounded_reference(a, a_scale, b, b_scale, layout_metadata, layout):
    a_f = a.float() * a_scale.float().repeat_interleave(128, dim=-1)
    b_f = _dequantize_weights(b, b_scale)
    return ref_moe_grouped_gemm(a_f, b_f, layout_metadata, layout, torch.bfloat16)


def prepare(case, implementations):
    """Bind the bounded oracle and eager baseline to this benchmark case only."""
    if case._call.signature.name != _OPERATOR:
        return implementations
    layout = case.arguments["layout"]
    if layout.selection_key != "tight_physical_psum":
        return implementations
    _, _, weights, scales, _ = case.inputs
    if (
        weights.device.type != "musa"
        or weights.dtype != torch.uint8
        or scales.dtype != torch.float8_e8m0fnu
        or not weights.is_contiguous()
        or not scales.is_contiguous()
        or weights.numel() * _INDEX_BYTES_PER_PACKED_BYTE < _LARGE_INDEX_BYTES
        or implementations.get("torch") is not case.reference
    ):
        return implementations

    def reference(a, a_scale, b, b_scale, layout_metadata):
        return _bounded_reference(a, a_scale, b, b_scale, layout_metadata, layout)

    case.__dict__.update(reference=reference, torch=reference)
    print("  [compat] torch: bound the temporary index for large MXFP4 weight unpack")
    return {**implementations, "torch": reference}
