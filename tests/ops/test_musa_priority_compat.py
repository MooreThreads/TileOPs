"""MUSA W4A8 repacking keeps per-call scale semantics across the upstream interface change."""

import pytest
import torch

from tests.workload_test_base import check
from tileops.backend import BUILTIN
from tileops.gemm import GEMMW4A8FwdOp
from workloads.gemm import GEMMW4A8Workload

pytestmark = [pytest.mark.mp31, pytest.mark.smoke]


@pytest.mark.parametrize("m,n,k", [(1, 16, 128), (17, 112, 384), (64, 256, 512)])
def test_w4a8_optional_repack_scales_are_read_by_each_gemm(m, n, k):
    workload = GEMMW4A8Workload(m, n, k, 128)
    inputs = workload.gen_inputs()
    op = GEMMW4A8FwdOp(target=BUILTIN)
    raw, scales = inputs[1], inputs[2]
    before = raw.clone()
    before_scales = scales.view(torch.uint8).clone()
    plain = op.repack(raw)
    prepared = op.repack(raw, weight_group_scale=scales)
    assert prepared.data_ptr() != raw.data_ptr()
    torch.testing.assert_close(raw, before, rtol=0, atol=0)
    torch.testing.assert_close(scales.view(torch.uint8), before_scales, rtol=0, atol=0)
    torch.testing.assert_close(prepared, plain, rtol=0, atol=0)

    def with_weight(weight):
        def run(activation, _raw, group_scale, channel_scale, token_scale):
            return op(activation, weight, group_scale, channel_scale, token_scale)

        return run

    for changed in (scales, (-scales.float() * 0.5).to(scales.dtype)):
        raw_inputs = (inputs[0], raw, changed, *inputs[3:])
        for weight in (plain, prepared, prepared.clone()):
            check(workload, op, *raw_inputs, runs=with_weight(weight))
