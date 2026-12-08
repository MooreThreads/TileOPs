"""Check native MUSA arithmetic through public dispatch, including edge values."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tileops.elementwise import AbsFwdOp, NegFwdOp, RoundFwdOp, SignFwdOp

pytestmark = [
    pytest.mark.in_tree_kernels,
    pytest.mark.smoke,
    pytest.mark.skipif(
        not hasattr(torch, "musa") or not torch.musa.is_available(), reason="requires MUSA"
    ),
]


class _NoTorchArithmetic(TorchDispatchMode):
    """Allocation and view operations are allowed; arithmetic must be native."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func.name().split(".")[0] not in {
            "aten::abs",
            "aten::neg",
            "aten::sign",
            "aten::round",
            "aten::rsub",
            "aten::sub",
            "aten::mul",
            "aten::div",
            "aten::where",
        }, f"arithmetic fell back to PyTorch: {func}"
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize(
    "op_type,reference", [(AbsFwdOp, torch.abs), (NegFwdOp, torch.neg), (SignFwdOp, torch.sign)]
)
def test_integer_unary_native(dtype, op_type, reference):
    limits = torch.iinfo(dtype)
    values = [limits.min, limits.min + 1, 0, 1, limits.max - 1, limits.max]
    if dtype != torch.uint8:
        values += [-1, -3]
    if dtype == torch.int64:
        values += [-(2**53 + 1), 2**53 + 1]
    # Retain every edge value and exercise a partial final vector/tile.
    source = torch.tensor(values * 19 + [0], dtype=dtype)
    device_source = source.to("musa")
    op = op_type()
    with _NoTorchArithmetic():
        actual = op(device_source)
    torch.testing.assert_close(actual.cpu(), reference(source), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("decimals", [-40, -3, -1, 1, 2, 40])
def test_round_decimals_native(dtype, decimals):
    values = [0, -0.0, 1.25, -1.25, 2.75, -2.75, 15, 25, -15, -25, 1234, -1234]
    if dtype.is_floating_point:
        values += [float("inf"), -float("inf"), float("nan")]
    source = torch.tensor(values * 7, dtype=dtype)
    expected = torch.round(source.float(), decimals=decimals).to(dtype)
    op = RoundFwdOp(decimals=decimals)
    with _NoTorchArithmetic():
        actual = op(source.to("musa"))
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    if dtype.is_floating_point:
        zero = expected == 0
        assert torch.equal(torch.signbit(actual[zero]), torch.signbit(expected[zero]))
