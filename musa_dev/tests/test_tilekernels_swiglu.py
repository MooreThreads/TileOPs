"""TileKernels MUSA adaptation preserves source and numerical semantics."""

from importlib import import_module

import pytest
import torch
from tilelang import language as T

from tileops.musa.compat.tilekernels_compat import import_tilekernels
from tileops.musa.compat.tilekernels_swiglu import without_cuda_prefetch
from workloads.numerics import reference_tolerance

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(), reason="requires MUSA"
)


@pytest.fixture(scope="module")
def provider():
    source = import_module("tile_kernels.quant.swiglu_forward_cuda")
    original = source.get_swiglu_forward_and_per_token_cast_kernel_cuda
    prefetch = source.PREFETCH_SOURCE
    quant = import_tilekernels("tile_kernels.quant")
    yield quant, source, original, prefetch
    assert source.get_swiglu_forward_and_per_token_cast_kernel_cuda is original
    assert prefetch == source.PREFETCH_SOURCE


@pytest.mark.parametrize("dtype,fmt", [(torch.bfloat16, "bf16"), (torch.float32, "fp32")])
@pytest.mark.parametrize("limit,weighted", [(None, False), (None, True), (2.0, False), (2.0, True)])
def test_swiglu_matches_cpu_and_reads_new_inputs(provider, dtype, fmt, limit, weighted):
    quant, *_ = provider
    generator = torch.Generator().manual_seed(17)
    host = (torch.randn(5, 256, generator=generator) * 3).to(dtype)
    host_scale = torch.tensor([0.0, -1.0, 0.5, 2.0, -0.25]) if weighted else None
    scale = None if host_scale is None else host_scale.to("musa")
    value = host.to("musa")
    for fresh in (host, -host):
        value.copy_(fresh)
        gate, up = fresh.float().chunk(2, dim=-1)
        if limit is not None:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        expected = torch.nn.functional.silu(gate) * up
        if host_scale is not None:
            expected *= host_scale[:, None]
        actual = quant.swiglu_forward(value, fmt, topk_weights=scale, clamp_value=limit)
        torch.testing.assert_close(actual.cpu(), expected.to(dtype), **reference_tolerance(dtype))
        torch.testing.assert_close(value.cpu(), fresh, rtol=0, atol=0)
        if scale is not None:
            torch.testing.assert_close(scale.cpu(), host_scale, rtol=0, atol=0)


def test_prefetch_removal_leaves_the_original_tir_intact(provider):
    _, source, original, prefetch = provider
    common = import_module("tile_kernels.quant.common")
    config = common.get_cast_output_config("bf16", (1, 1), False, False, False)
    prim = original.get_tir(
        128,
        0,
        128,
        False,
        False,
        None,
        False,
        in_dtype=T.bfloat16,
        out_config=config,
        num_sms=torch.musa.get_device_properties(0).multi_processor_count,
        use_pdl=False,
    )
    before = prim.script(show_meta=True)
    assert "prefetch.global.L2" in before
    adapted = without_cuda_prefetch(prim, prefetch)
    assert "prefetch.global.L2" not in adapted.script(show_meta=True)
    assert "tk_prefetch_l2" not in adapted.script(show_meta=True)
    assert prim.script(show_meta=True) == before
    assert prefetch == source.PREFETCH_SOURCE
    with pytest.raises(RuntimeError, match="structure changed"):
        without_cuda_prefetch(prim, prefetch + "\n// unexpected source change")
