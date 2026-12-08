"""Native PyTorch FP32 grouped matrix multiplication."""

import torch


def grouped_mm_fp32(a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return torch._grouped_mm(a.float(), b.float(), offs=offsets)
