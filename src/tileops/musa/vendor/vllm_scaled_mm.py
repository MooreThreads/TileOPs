"""INT8 specialization of vLLM 0.34.0's triton_scaled_mm pointer path."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scaled_mm_kernel(
    a_ptr,
    b_ptr,
    scale_a_ptr,
    scale_b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SCALAR_A: tl.constexpr,
    SCALAR_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    rows = (pid // num_pid_n) * BM + tl.arange(0, BM).to(tl.int64)
    cols = (pid % num_pid_n) * BN + tl.arange(0, BN).to(tl.int64)
    offsets_k = tl.arange(0, BK).to(tl.int64)
    a_ptrs = a_ptr + rows[:, None] * stride_am + offsets_k[None, :] * stride_ak
    b_ptrs = b_ptr + offsets_k[:, None] * stride_bk + cols[None, :] * stride_bn
    accumulator = tl.zeros((BM, BN), tl.int32)
    for _ in range(tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, (rows[:, None] < M) & (offsets_k[None, :] < K), 0)
        b = tl.load(b_ptrs, (offsets_k[:, None] < K) & (cols[None, :] < N), 0)
        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
        offsets_k += BK
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    if SCALAR_A:
        result = accumulator.to(tl.float32) * tl.load(scale_a_ptr)
    else:
        result = accumulator.to(tl.float32) * tl.load(scale_a_ptr + rows, rows < M, 0)[:, None]
    if SCALAR_B:
        result *= tl.load(scale_b_ptr)
    else:
        result *= tl.load(scale_b_ptr + cols, cols < N, 0)[None, :]
    if HAS_BIAS:
        result += tl.load(bias_ptr + cols, cols < N, 0)[None, :]
    tl.store(
        c_ptr + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N)
    )


def scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    rows, reduction = a.shape
    cols = b.size(1)
    size = max(32, triton.next_power_of_2(rows))
    if size <= 32:
        tile = (64, 64 if cols < 8192 else 128, 256)
    elif size <= 64:
        tile = (64, 64, 256)
    elif size <= 128:
        tile = (64, 128, 128)
    else:
        tile = (128, 128, 128)
    out = torch.empty((rows, cols), dtype=out_dtype, device=a.device)
    grid = (triton.cdiv(rows, tile[0]) * triton.cdiv(cols, tile[1]),)
    _scaled_mm_kernel[grid](
        a,
        b,
        scale_a,
        scale_b,
        out,
        bias,
        rows,
        cols,
        reduction,
        *a.stride(),
        *b.stride(),
        *tile,
        scale_a.numel() == 1,
        scale_b.numel() == 1,
        bias is not None,
    )
    return out
