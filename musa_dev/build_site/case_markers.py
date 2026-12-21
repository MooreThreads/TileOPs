"""Enable portable public-contract tests through the MUSA evaluation entry point."""

import pytest

_W4A8_PUBLIC_TESTS = {
    "test_gemm_w4a8",
    "test_gemm_w4a8_takes_group_scales_of_either_sign",
    "test_gemm_w4a8_request_tune_keeps_results",
    "test_gemm_w4a8_repack_refuses_a_partial_unit",
    "test_gemm_w4a8_repack_refuses_group_scales_of_another_shape",
    "test_gemm_w4a8_refuses_a_group_other_than_128",
    "test_gemm_w4a8_repack_refuses_an_empty_axis",
}
_GATED_PUBLIC_TESTS = {
    "test_gated_decode_reference",
    "test_gated_decode_shape_boundaries",
    "test_gated_decode_reject_dtype",
    "test_gated_decode_coverage_gap",
    "test_gated_decode_compile",
}
_COMPILE_PUBLIC_TESTS = {
    "test_a_cold_op_traces_fullgraph_and_matches_eager",
    "test_the_fake_reports_what_the_op_returns",
    "test_the_traced_graph_holds_only_this_ops_operator",
}


def enable_portable_tests(config, items):
    """Add MP31 coverage before the shared architecture filter runs.

    Review public test functions, not shapes or individual parameter IDs. CUDA graph
    and implementation-layout tests retain their original restrictions. Without the
    MUSA evaluator, no shared marker or test file is changed.
    """
    if config.getoption("--tileops-device").split(":", 1)[0] != "musa":
        return
    for item in items:
        if item.get_closest_marker("cuda_only") or item.get_closest_marker("cuda_graph"):
            continue
        path = item.nodeid.split("::", 1)[0]
        name = getattr(item, "originalname", item.name)
        if (
            path == "tests/ops/test_hyper_connection.py"
            and name == "test_hyper_connection_pre_fits_its_projection_ring_to_shared_memory"
        ):
            # This calls the CUDA HyperConnectionPreKernel directly and checks its SM90 ring.
            if item.get_closest_marker("sm90") is None:
                item.add_marker(pytest.mark.sm90)
            continue
        portable = (path == "tests/ops/test_gemm.py" and name in _W4A8_PUBLIC_TESTS) or (
            path == "tests/ops/test_gated_decode.py" and name in _GATED_PUBLIC_TESTS
        )
        if (
            path == "tests/ops/test_topk_select_tail.py"
            and name == "test_topk_select_keeps_duplicate_tail_with_default_fill"
        ):
            portable = True
        if path == "tests/ops/test_compile_boundary.py" and name in _COMPILE_PUBLIC_TESTS:
            params = getattr(getattr(item, "callspec", None), "params", {})
            op = getattr(params.get("case"), "op_cls", None)
            portable = getattr(op, "__name__", None) == "GEMMW4A8FwdOp"
        if portable and item.get_closest_marker("mp31") is None:
            item.add_marker(pytest.mark.mp31)
