"""MUSA benchmark adapters restore shared state and preserve unrelated comparisons."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks import api as bench
from tileops.musa.fallback import decoder_benchmarks as adapter


def _case(name="FusedGatedDeltaNetDecodeFwdOp", *, written=True):
    x, state = torch.tensor([2.0]), torch.tensor([3.0])

    def advance(x, state):
        state.add_(x)
        return state.clone()

    return SimpleNamespace(
        torch=advance,
        reference=lambda x, state: x + state,
        inputs=(x, state),
        _call=SimpleNamespace(
            signature=SimpleNamespace(name=name, inputs={"x": None, "state": None}),
            written=frozenset({"state"}) if written else frozenset(),
        ),
    )


@pytest.mark.parametrize("compile", [False, True])
def test_private_state_reset(monkeypatch, compile):
    monkeypatch.setattr(adapter, "compiled_reference", lambda fn, **kwargs: fn)
    case = _case()
    implementations = adapter.torch_baselines(case, compile=compile)
    assert len(implementations) == 1 + compile
    states = [impl.args[1] for impl in implementations.values()]
    assert len({tensor.data_ptr() for tensor in states}) == len(states)
    for impl in implementations.values():
        for _ in range(2):
            impl.reset()
            torch.testing.assert_close(impl.run(*impl.args), torch.tensor([5.0]))
        torch.testing.assert_close(case.inputs[1], torch.tensor([3.0]))


@pytest.mark.parametrize(
    "module,op",
    [
        ("bench_block_index_prepare", "BlockIndexPrepareFwdOp"),
        ("bench_relu_index_scores", "ReLUIndexScoresFwdOp"),
        ("bench_gated_decode", "GatedResidualMixFwdOp"),
        ("bench_gated_decode", "GatedResidualProjectionFwdOp"),
        ("bench_gated_decode", "FusedGatedDeltaNetDecodeFwdOp"),
        ("bench_gated_decode", "MoEResidualMergeFwdOp"),
        ("bench_hyper_connection", "HyperConnectionPostPreFwdOp"),
    ],
)
def test_case_local_comparison(monkeypatch, module, op):
    def compare(runner, implementations):
        return implementations

    monkeypatch.setattr(bench.Runner, "compare", compare)
    monkeypatch.setattr(adapter, "bench_device", lambda: SimpleNamespace(type="musa"))
    monkeypatch.setattr(adapter, "compiled_reference", lambda fn, **kwargs: fn)
    runner = SimpleNamespace(case=_case(op, written=False))
    original = {"upstream": object()}
    with pytest.MonkeyPatch.context() as patch:
        adapter.install(SimpleNamespace(__name__=module), patch)
        result = bench.Runner.compare(runner, original)
        assert set(result) == {"torch-ref(musa)", "torch-compile(musa)"}
        expected = runner.case.reference if op == "ReLUIndexScoresFwdOp" else runner.case.torch
        assert result["torch-ref(musa)"] is expected
        unrelated = SimpleNamespace(case=_case("HyperConnectionPreFwdOp", written=False))
        assert bench.Runner.compare(unrelated, original) is original
    assert bench.Runner.compare is compare
    assert set(original) == {"upstream"}


def test_cuda_does_not_install_adapter(monkeypatch):
    monkeypatch.setattr(adapter, "bench_device", lambda: SimpleNamespace(type="cuda"))
    original = bench.Runner.compare
    with pytest.MonkeyPatch.context() as patch:
        adapter.install(SimpleNamespace(__name__="bench_gated_decode"), patch)
        assert bench.Runner.compare is original
