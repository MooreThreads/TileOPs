"""Regression coverage for MUSA reference compilation and exact scale checks."""

import shutil
import subprocess

import pytest
import torch

from tileops.musa.compat.triton import lower_fpclass_f32
from workloads.sampling import min_p_mask

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        not hasattr(torch, "musa") or not torch.musa.is_available(), reason="requires MUSA"
    ),
]


@pytest.mark.parametrize("lanes", [1, 2, 4])
@pytest.mark.parametrize("numeric_id", [False, True])
def test_fpclass_rewrite_is_valid_llvm(tmp_path, lanes, numeric_id):
    assembler = shutil.which("llvm-as") or "/usr/local/musa/bin/llvm-as"
    dtype = "float" if lanes == 1 else f"<{lanes} x float>"
    boolean = "i1" if lanes == 1 else f"<{lanes} x i1>"
    suffix = "f32" if lanes == 1 else f"v{lanes}f32"
    result = "%0" if numeric_id else "%classified"
    source = (
        f"define {boolean} @classify({dtype} %x) {{\nentry:\n"
        f"  {result} = call {boolean} @llvm.is.fpclass.{suffix}({dtype} %x, i32 504)\n"
        f"  ret {boolean} {result}\n}}\n"
        f"declare {boolean} @llvm.is.fpclass.{suffix}({dtype}, i32 immarg)\n"
    )
    lowered = lower_fpclass_f32(source)
    assert "@llvm.is.fpclass" not in lowered
    ir = tmp_path / "classification.ll"
    ir.write_text(lowered)
    subprocess.run([assembler, str(ir), "-o", str(tmp_path / "classification.bc")], check=True)


def test_compiled_float_classification():
    def classify(x):
        return torch.stack((torch.isfinite(x), torch.isnan(x), torch.isinf(x)))

    source = (
        torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1.0, -1.0, 1e-40])
        .repeat(256)
        .reshape(4, -1)
    )
    got = torch.compile(classify, fullgraph=True)(source.to("musa"))
    torch.testing.assert_close(got.cpu(), classify(source))


def test_compiled_log_softmax():
    def reference(x):
        return torch.log_softmax(x, dim=-1)

    source = torch.linspace(-20, 20, 4 * 2048).reshape(4, 2048).to(torch.bfloat16)
    got = torch.compile(reference, fullgraph=True)(source.to("musa"))
    torch.testing.assert_close(got.cpu(), reference(source), rtol=0.02, atol=0.02)


def test_compiled_min_p_mask():
    source = torch.linspace(-20, 20, 4 * 2048).reshape(4, 2048)
    min_p = torch.tensor([0.0, 0.1, 0.5, 1.0])
    got = torch.compile(min_p_mask, fullgraph=True)(source.to("musa"), min_p.to("musa"))
    torch.testing.assert_close(got.cpu(), min_p_mask(source, min_p), rtol=0, atol=0)


def test_matrix_division_preserves_exact_power_of_two_ratios():
    weights = torch.arange(1, 1025, dtype=torch.float32).reshape(4, 256) / 32
    scales = torch.tensor([2.0**-22, 2.0**-7, 0.5, 2.0])[:, None]
    folded = weights * scales
    got = folded.to("musa") / weights.to("musa")
    torch.testing.assert_close(got.cpu(), folded / weights, rtol=0, atol=0)
