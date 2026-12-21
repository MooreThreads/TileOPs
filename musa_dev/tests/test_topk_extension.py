"""The vLLM MUSA TopK extension builds with native Torch headers on CPATH."""

import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import torch

from tileops.musa.vendor.vllm_musa_indexer_topk import _entry

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(), reason="requires MUSA"
)


def test_first_build_and_reload_with_native_torch_headers():
    # A new extension name guarantees a real first compile without changing cache settings.
    name = "tileops_topk_headers_" + uuid.uuid4().hex
    source = """
import sys
import torch
import torch_musa
from torch_musa.utils import musa_extension
original_load = musa_extension.load

def load_for_probe(_name, sources, **kwargs):
    kwargs["verbose"] = True
    return original_load(sys.argv[1], sources, **kwargs)

musa_extension.load = load_for_probe
from tileops.musa.vendor.vllm_musa_indexer_topk import _entry
_entry(*torch.musa.get_device_capability())
x = torch.tensor([[1., 4., 2., 3.]], device="musa")
ends = torch.tensor([4], dtype=torch.int32, device="musa")
y = torch.empty((1, 2), dtype=torch.int32, device="musa")
torch.ops.tileops_vllm_musa.indexer_topk(x, ends, y, 2)
torch.musa.synchronize()
assert set(y.cpu().flatten().tolist()) == {1, 3}
print("TOPK_LOAD_AND_RUN_OK")
"""
    env = dict(os.environ)
    native_include = str(Path(torch.__file__).resolve().parent / "include")
    env["CPATH"] = os.pathsep.join(filter(None, (native_include, env.get("CPATH"))))
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", source, name],
            env=env,
            text=True,
            capture_output=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "TOPK_LOAD_AND_RUN_OK" in result.stdout


@pytest.mark.parametrize("keys,k,tied", [(128, 512, False), (1033, 512, False), (8192, 2048, True)])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_topk_lengths_strides_and_repeated_calls(keys, k, tied, index_dtype):
    entry = _entry(*torch.musa.get_device_capability())
    generator = torch.Generator().manual_seed(19)
    values = torch.randn(3, keys, generator=generator)
    if tied:
        values.zero_()
    logits = torch.empty((3, 2 * keys), device="musa")[:, ::2]
    lengths_cpu = torch.tensor([0, keys // 3, keys + 7], dtype=index_dtype)
    lengths = torch.empty(6, dtype=index_dtype, device="musa")[::2]
    lengths.copy_(lengths_cpu)
    storage = torch.full((3, 2 * k), -777, dtype=torch.int32, device="musa")
    out = storage[:, ::2]
    stream = torch.musa.Stream()
    for fresh in (values, -values):
        logits.copy_(fresh)
        storage.fill_(-777)
        stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(stream):
            entry(logits, lengths, out, k)
        stream.synchronize()
        actual = out.cpu()
        for row, length in enumerate(lengths_cpu.tolist()):
            length = min(keys, max(0, length))
            selected = min(k, length)
            expected = torch.full((k,), -1, dtype=torch.int32)
            expected[:selected] = torch.argsort(fresh[row, :length], descending=True, stable=True)[
                :selected
            ].to(torch.int32)
            torch.testing.assert_close(actual[row].sort().values, expected.sort().values)
        assert torch.equal(storage[:, 1::2].cpu(), torch.full((3, k), -777, dtype=torch.int32))
