"""MUSA baseline availability uses the current benchmark adapter."""

from types import SimpleNamespace

import pytest

from benchmarks import baselines

pytestmark = pytest.mark.smoke


def test_missing_musa_vllm_baseline_names_the_missing_vendor(monkeypatch):
    monkeypatch.setattr(baselines, "bench_device", lambda: SimpleNamespace(type="musa"))
    assert baselines._unavailable("vllm.missing", "vllm") == (
        "vllm.missing has no vendored vLLM implementation for MUSA"
    )


def test_musa_distribution_is_accepted_for_a_cuda_baseline(monkeypatch):
    monkeypatch.setattr(baselines, "bench_device", lambda: SimpleNamespace(type="musa"))
    monkeypatch.setattr(baselines, "_has_musa_distribution", lambda library: True)
    monkeypatch.setattr(baselines, "_installed", lambda package: True)
    assert baselines._unavailable("deep_gemm", "deepgemm") is None
