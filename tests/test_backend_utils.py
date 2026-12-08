"""Backend device facts and builtin builders survive the current dispatch protocol."""

from types import SimpleNamespace

import pytest

from tileops._utils import device, utils
from tileops.backend import _dispatch, _registry

pytestmark = pytest.mark.smoke


def test_device_facts_preserve_backend_tuning_fields(monkeypatch):
    monkeypatch.setattr(device, "current_accelerator_type", lambda: "privateuseone")
    facts = SimpleNamespace(arch=31, sm_count=128, smem_budget=192 * 1024)
    tuning = _dispatch.TuningFacts(
        calibration="s5000",
        threads_per_sm=2048,
        regs_per_sm=65536,
        smem_per_sm=192 * 1024,
        l2_bytes=50 * 1024 * 1024,
        tensor_core_rates=(),
        hbm_rate=1e12,
        launch_latency=1e-6,
        hbm_latency=2e-7,
        cta_interval=3e-8,
    )
    seen = []

    def read(dev):
        seen.append(dev)
        return facts, tuning

    monkeypatch.setattr(_dispatch, "device_facts_and_tuning", read)
    actual = utils.device_facts(2)
    assert seen[0].type == "privateuseone"
    assert seen[0].index == 2
    assert actual.arch == 31
    assert actual.smem_budget == 192 * 1024
    for name in tuning._fields:
        assert getattr(actual, name) == getattr(tuning, name)


def test_registry_restore_rolls_back_builtin_builders():
    before = _registry.snapshot()
    key = ("RMSNormFwdOp", "privateuseone")
    try:
        _registry.BUILTIN_BUILDERS[key] = lambda *args: None
    finally:
        _registry.restore(before)
    assert before.builtin_builders == _registry.BUILTIN_BUILDERS
