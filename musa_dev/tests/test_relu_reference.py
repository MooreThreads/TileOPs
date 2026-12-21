"""The MUSA wide-offset oracle preserves exact scores, windows and patch scope."""

from types import SimpleNamespace

import pytest
import torch

from tileops.musa.fallback import relu_index_scores as adapter
from workloads.attention.relu_index_scores import ReLUIndexScoresWideOffsetsWorkload


def test_bounded_reference_matches_public_oracle(monkeypatch):
    batch, queries, heads, dim, keys = 2, 137, 4, 128, 17
    q_rows = (torch.arange(batch * queries).reshape(batch, queries) % 5 - 2).bfloat16()
    k_rows = (torch.arange(batch * keys).reshape(batch, keys) % 3 + 1).bfloat16()
    q = q_rows[:, :, None, None].expand(batch, queries, heads, dim).contiguous()
    k = k_rows[:, :, None].expand(batch, keys, dim).contiguous()
    starts = (torch.arange(batch * queries).reshape(batch, queries) % keys).int()
    ends = (starts + 2).clamp(max=keys)
    ends[:, ::3] = starts[:, ::3]  # Empty windows, including across masking/slab tails.
    workload = ReLUIndexScoresWideOffsetsWorkload(batch, queries, heads, dim, keys)
    inputs = q, k, starts, ends
    pristine = [x.clone() for x in inputs]
    expected = workload.ref_program(*inputs)
    monkeypatch.setattr(adapter, "_SCORE_SLAB_BYTES", 4 * keys * 70)
    actual = adapter.bounded_reference(workload, *inputs)
    assert torch.equal(actual, expected)
    assert actual.dtype == expected.dtype
    for value, before in zip(inputs, pristine, strict=True):
        assert torch.equal(value, before)


@pytest.mark.parametrize(
    "device,queries,expected",
    [
        ("cpu", 16385, "original"),
        ("cuda", 16385, "original"),
        ("musa", 16383, "original"),
        ("musa", 16384, "bounded"),
        ("musa", 16385, "bounded"),
    ],
)
def test_device_size_gate_and_restoration(monkeypatch, device, queries, expected):
    cls = ReLUIndexScoresWideOffsetsWorkload
    monkeypatch.setattr(cls, "ref_program", lambda *args: "original")
    monkeypatch.setattr(adapter, "bounded_reference", lambda *args: "bounded")
    original = cls.ref_program
    q = SimpleNamespace(shape=(2, queries, 4, 128), device=SimpleNamespace(type=device))
    k = SimpleNamespace(shape=(2, 65536, 128))
    with pytest.MonkeyPatch.context() as patch:
        adapter.install(patch)
        assert cls().ref_program(q, k, None, None) == expected
    assert cls.ref_program is original
