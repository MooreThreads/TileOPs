"""MUSA collection expands public coverage without enabling CUDA implementation tests."""

from types import SimpleNamespace

import pytest

from musa_dev.build_site.case_markers import enable_portable_tests


def _item(path, name, *, op=None, markers=()):
    held = {name: True for name in markers}
    return SimpleNamespace(
        nodeid=f"{path}::{name}[case]",
        name=name,
        originalname=name,
        callspec=SimpleNamespace(
            params={"case": SimpleNamespace(op_cls=SimpleNamespace(__name__=op))}
        ),
        get_closest_marker=held.get,
        add_marker=lambda marker: held.setdefault(marker.name, marker),
    )


def test_public_and_cuda_specific_cases_remain_distinct():
    path = "tests/ops/test_gemm.py"
    public = _item(path, "test_gemm_w4a8", markers=("sm90",))
    layout = _item(path, "test_w4a8_repack_kernel_matches_the_reference", markers=("sm90",))
    graph = _item(path, "test_gemm_w4a8", markers=("sm90", "cuda_graph"))
    cuda_only = _item(path, "test_gemm_w4a8", markers=("sm90", "cuda_only"))
    enable_portable_tests(
        SimpleNamespace(getoption=lambda key: "musa:0"), [public, layout, graph, cuda_only]
    )
    assert public.get_closest_marker("mp31")
    assert public.get_closest_marker("sm90")
    assert not any(item.get_closest_marker("mp31") for item in (layout, graph, cuda_only))


@pytest.mark.parametrize(
    "name",
    [
        "test_a_cold_op_traces_fullgraph_and_matches_eager",
        "test_the_fake_reports_what_the_op_returns",
        "test_the_traced_graph_holds_only_this_ops_operator",
    ],
)
def test_compile_contract_only_extends_the_reviewed_operator(name):
    path = "tests/ops/test_compile_boundary.py"
    w4a8 = _item(path, name, op="GEMMW4A8FwdOp", markers=("sm90",))
    other = _item(path, name, op="GEMMW4A16FwdOp", markers=("sm90",))
    enable_portable_tests(SimpleNamespace(getoption=lambda key: "musa"), [w4a8, other])
    assert w4a8.get_closest_marker("mp31")
    assert not other.get_closest_marker("mp31")


def test_cuda_collection_is_unchanged():
    item = _item("tests/ops/test_gemm.py", "test_gemm_w4a8", markers=("sm90",))
    enable_portable_tests(SimpleNamespace(getoption=lambda key: "cuda"), [item])
    assert not item.get_closest_marker("mp31")


@pytest.mark.parametrize(
    "name",
    [
        "test_gated_decode_reference",
        "test_gated_decode_shape_boundaries",
        "test_gated_decode_reject_dtype",
        "test_gated_decode_coverage_gap",
        "test_gated_decode_compile",
    ],
)
def test_gated_public_contracts_run_on_musa_without_enabling_cuda_graph(name):
    path = "tests/ops/test_gated_decode.py"
    public = _item(path, name, markers=("sm90",))
    graph = _item(path, "test_gated_decode_graph", markers=("sm90",))
    enable_portable_tests(SimpleNamespace(getoption=lambda key: "musa"), [public, graph])
    assert public.get_closest_marker("mp31")
    assert not graph.get_closest_marker("mp31")


@pytest.mark.parametrize("device", ["musa", "cuda"])
def test_cuda_projection_ring_is_only_restricted_by_the_musa_entrypoint(device):
    item = _item(
        "tests/ops/test_hyper_connection.py",
        "test_hyper_connection_pre_fits_its_projection_ring_to_shared_memory",
    )
    enable_portable_tests(SimpleNamespace(getoption=lambda key: device), [item])
    assert bool(item.get_closest_marker("sm90")) == (device == "musa")
    assert not item.get_closest_marker("mp31")


def test_topk_public_tail_contract_does_not_enable_cuda_graph():
    path = "tests/ops/test_topk_select_tail.py"
    public = _item(
        path, "test_topk_select_keeps_duplicate_tail_with_default_fill", markers=("sm90",)
    )
    graph = _item(
        path,
        "test_topk_select_tail_graph_reads_new_tail_and_windows",
        markers=("sm90", "cuda_graph"),
    )
    enable_portable_tests(SimpleNamespace(getoption=lambda key: "musa"), [public, graph])
    assert public.get_closest_marker("mp31")
    assert not graph.get_closest_marker("mp31")
