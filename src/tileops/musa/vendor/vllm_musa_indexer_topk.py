"""Load the isolated vLLM MUSA staged radix selector without the vLLM runtime."""

from functools import cache
from pathlib import Path

import torch


@cache
def _entry(major, minor):
    from torch_musa.utils.musa_extension import load

    source = Path(__file__).resolve().parents[1] / "csrc" / "vllm_musa_indexer_topk.mu"
    native_include = Path(torch.__file__).resolve().parent / "include"
    # Torch MUSA supplies converted headers via -isystem. CPATH would otherwise
    # put raw Torch/CUDA headers first. Mark the raw directories as system paths
    # after the converted ones; MCC deduplicates matching CPATH entries there.
    flags = [
        f"--offload-arch=mp_{major}{minor}",
        "-isystem",
        str(native_include),
        "-isystem",
        str(native_include / "torch/csrc/api/include"),
    ]
    load(
        "tileops_vllm_musa_indexer_topk",
        [str(source)],
        extra_musa_cflags=flags,
        is_python_module=False,
    )
    return torch.ops.tileops_vllm_musa.indexer_topk


def benchmark_row(workload, ends):
    entry = _entry(*torch.musa.get_device_capability(ends.device))
    rows = workload.batch * workload.seq_len
    lengths = ends.reshape(rows)
    result = torch.empty(rows, workload.topk, dtype=torch.int32, device=ends.device)
    shape = (workload.batch, workload.seq_len, 1, workload.topk)

    def run(logits, *_):
        entry(logits.reshape(rows, workload.seq_len_kv), lengths, result, workload.topk)
        return result.view(shape)

    return run
