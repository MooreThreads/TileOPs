"""MUSA reference edge cases checked against CPU semantics."""

import math

import pytest
import torch
import torch.nn.functional as F

from tileops.elementwise import LogFwdOp
from tileops.pool import MaxPool2dIndicesFwdOp
from tileops.reduction import LogSumExpFwdOp

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        not hasattr(torch, "musa") or not torch.musa.is_available(), reason="requires MUSA"
    ),
]


def test_log_subnormal_reference():
    x = torch.tensor([-1.0, -0.0, 0.0, 2.0**-149, 1e-38, 1.0, float("inf"), float("nan")])
    device_x = x.to("musa")
    expected = torch.log(x)
    for got in (torch.log(device_x), LogFwdOp()(device_x)):
        torch.testing.assert_close(got.cpu(), expected, equal_nan=True)


@pytest.mark.parametrize("keepdim", [False, True])
def test_logsumexp_infinite_rows_reference(keepdim):
    x = torch.full((4, 102392), -float("inf"))
    x[1, -1] = 3
    x[2, -1] = float("inf")
    x[3, -1] = float("nan")
    expected = torch.logsumexp(x, -1, keepdim=keepdim)
    device_x = x.to("musa")
    got = torch.logsumexp(device_x, -1, keepdim=keepdim)
    torch.testing.assert_close(got.cpu(), expected, equal_nan=True)
    got = LogSumExpFwdOp(dim=-1, keepdim=keepdim)(device_x)
    torch.testing.assert_close(got.cpu(), expected, equal_nan=True)


def test_max_pool_indices_negative_infinity_reference():
    x = torch.full((2, 3, 16, 32), -float("inf"))
    x[0, 0, 3, 3] = 1
    expected = F.max_pool2d(x, 3, 2, 1, return_indices=True)
    device_x = x.to("musa")
    for got in (
        F.max_pool2d(device_x, 3, 2, 1, return_indices=True),
        F.max_pool2d_with_indices(device_x, 3, 2, 1),
        MaxPool2dIndicesFwdOp(kernel_size=3, stride=2, padding=1)(device_x),
    ):
        for actual, want in zip(got, expected, strict=True):
            torch.testing.assert_close(actual.cpu(), want, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape,dim", [((2, 8192), -1), ((4, 8, 256), 0), ((2, 3, 9), 1), ((2, 3, 9), None)]
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmin_first_nan_matches_cpu(dtype, shape, dim, keepdim):
    from tileops.backend import BUILTIN
    from tileops.reduction import ArgminFwdOp

    x = torch.arange(math.prod(shape), dtype=torch.float32, device="cpu").reshape(shape).to(dtype)
    if dim is None:
        x.flatten()[0], x.flatten()[-1] = -float("nan"), float("nan")
    else:
        x.select(dim, 0).fill_(-float("nan"))
        x.select(dim, x.shape[dim] - 1).fill_(float("nan"))
    expected = torch.argmin(x, dim=dim, keepdim=keepdim)
    value = x.to("musa")
    output = torch.empty_like(expected, device="musa")
    actual = torch.argmin(value, dim=dim, keepdim=keepdim, out=output)
    assert actual is output
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    result = ArgminFwdOp(dim=dim, keepdim=keepdim, target=BUILTIN)(value)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
