"""MUSA graph replay for the operators introduced in the December upstream update."""

import pytest
import torch

from tests.workload_test_base import check
from tileops.attention import BlockIndexPrepareFwdOp, ReLUIndexScoresFwdOp, TopKSelectFwdOp
from tileops.sequence_modeling import HyperConnectionPostPreFwdOp
from workloads.attention.relu_index_scores import ReLUIndexScoresWorkload
from workloads.attention.topk_select import TopKSelectWorkload
from workloads.device import run_device
from workloads.workload_base import with_written_inputs

pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def musa_graph_allocator():
    """Older driver/runtime pairs cannot allocate from a captured graph pool."""
    if torch.device(run_device()).type != "musa":
        pytest.skip("requires MUSA graph support")
    x = torch.ones(16, device=run_device())
    graph = torch.musa.MUSAGraph()
    try:
        with torch.musa.graph(graph):
            result = x + 1
        graph.replay()
        torch.testing.assert_close(result, x + 1)
    except torch.AcceleratorError as exc:
        if "API call is not supported in the installed MUSA driver" not in str(exc):
            raise
        pytest.skip("MUSA driver cannot allocate during graph capture (also fails for x + 1)")


def _case(name):
    if name == "BlockIndexPrepareFwdOp":
        from tests.ops.test_block_index_prepare import _workload

        return _workload(keys=129, position=3), BlockIndexPrepareFwdOp()
    if name == "ReLUIndexScoresFwdOp":
        return ReLUIndexScoresWorkload(2, 5, 4, 128, 67), ReLUIndexScoresFwdOp()
    if name == "HyperConnectionPostPreFwdOp":
        from tests.ops.test_hyper_connection import _seam_call
        from workloads.sequence_modeling import HyperConnectionPostPreCall

        call = _seam_call([1])
        return HyperConnectionPostPreCall(call), HyperConnectionPostPreFwdOp(**call.arguments())
    from tests.ops.test_gated_decode import _case as gated_case

    return gated_case(name)


@pytest.mark.parametrize(
    "name",
    [
        "BlockIndexPrepareFwdOp",
        "ReLUIndexScoresFwdOp",
        "HyperConnectionPostPreFwdOp",
        "GatedResidualMixFwdOp",
        "GatedResidualProjectionFwdOp",
        "FusedGatedDeltaNetDecodeFwdOp",
        "MoEResidualMergeFwdOp",
    ],
)
@pytest.mark.mp31
def test_musa_new_ops_named_target(name):
    workload, op = _case(name)
    params = workload.arguments() if hasattr(workload, "arguments") else {}
    op = type(op)(**params, target="musa")
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


@pytest.mark.parametrize(
    "name",
    [
        "BlockIndexPrepareFwdOp",
        "ReLUIndexScoresFwdOp",
        "HyperConnectionPostPreFwdOp",
        "GatedResidualMixFwdOp",
        "GatedResidualProjectionFwdOp",
        "FusedGatedDeltaNetDecodeFwdOp",
        "MoEResidualMergeFwdOp",
    ],
)
def test_musa_new_ops_graph_replay(name, musa_graph_allocator):
    workload, op = _case(name)
    inputs = workload.gen_inputs()
    run = with_written_inputs(op)
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        run(*inputs)
    torch.musa.current_stream().wait_stream(stream)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        output = run(*inputs)

    def replay(*fresh):
        for dst, src in zip(inputs, fresh, strict=True):
            dst.copy_(src)
        graph.replay()
        return output

    # A new sample must be read from the captured addresses, including both GDN states.
    check(workload, op, *workload.gen_inputs(), runs=replay)


@pytest.mark.parametrize("keys", [128, 1033])
@pytest.mark.parametrize("tensor_offset", [False, True])
@pytest.mark.mp31
def test_musa_topk_tail(keys, tensor_offset):
    workload = TopKSelectWorkload(2, 3, keys, 2, 512, torch.float32, torch.int32, -1)
    inputs = workload.gen_inputs()
    offset = torch.tensor([11, 29], device=run_device(), dtype=torch.int32) if tensor_offset else 11
    tail = torch.tensor(
        [[-1, 29, 2147483647], [42, 18, -1]], device=run_device(), dtype=torch.int32
    )
    op = TopKSelectFwdOp(512, fill_value=-1)
    check(workload, op, *inputs, offset, tail)
    check(workload, op, *inputs, offset)
