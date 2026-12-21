"""Case-local MUSA baselines for the block indexer and decoder fusions."""

from benchmarks import api as bench
from benchmarks.baselines import compiled_reference, private_written
from benchmarks.timing import bench_device

_MODULES = {
    "bench_block_index_prepare",
    "bench_relu_index_scores",
    "bench_gated_decode",
    "bench_hyper_connection",
}
_OPS = {
    "BlockIndexPrepareFwdOp",
    "ReLUIndexScoresFwdOp",
    "HyperConnectionPostPreFwdOp",
    "GatedResidualMixFwdOp",
    "GatedResidualProjectionFwdOp",
    "FusedGatedDeltaNetDecodeFwdOp",
    "MoEResidualMergeFwdOp",
}


def torch_baselines(case, *, compile=True):
    """Keep the eager and compiled comparators' mutable inputs private and resettable."""
    reference = (
        case.reference if case._call.signature.name == "ReLUIndexScoresFwdOp" else case.torch
    )
    implementations = {"torch-ref(musa)": reference}
    if compile:
        implementations["torch-compile(musa)"] = compiled_reference(
            reference, preserve_precision=True
        )
    if case._call.written:
        return {tag: private_written(run, case) for tag, run in implementations.items()}
    return implementations


def install(module, patch):
    """Change only the seven operators' comparisons for the lifetime of one MUSA case.

    The evaluator owns and undoes *patch*. Other mHC operators retain their existing
    providers. The vendored MUSA provider has no fused post/pre entry, so that op is
    compared against explicitly named Torch baselines, never reported as vLLM.
    """
    if module.__name__.rpartition(".")[2] not in _MODULES or bench_device().type != "musa":
        return
    compare = bench.Runner.compare

    def compare_decoder(runner, implementations):
        if runner.case._call.signature.name in _OPS:
            implementations = torch_baselines(runner.case)
        return compare(runner, implementations)

    patch.setattr(bench.Runner, "compare", compare_decoder)
