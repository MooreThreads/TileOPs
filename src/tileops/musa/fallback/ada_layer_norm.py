"""Comparable Torch baselines for MUSA AdaLayerNorm evaluation."""

from benchmarks.api import TORCH_COMPILE_TAG, Implementation
from benchmarks.baselines import compiled_reference

_OPS = {"AdaLayerNormFwdOp", "AdaLayerNormZeroFwdOp"}
_TORCH_TAGS = {"torch-ref", TORCH_COMPILE_TAG}


def replace_noncomparable(runner, implementations):
    """Use the widened Torch program only where no original baseline is comparable."""
    if type(runner.op).__name__ not in _OPS or implementations.keys() != _TORCH_TAGS:
        return
    if not all(
        isinstance(implementation, Implementation) and implementation.noncomparable_reason
        for implementation in implementations.values()
    ):
        return

    compiled = compiled_reference(runner.case.reference, preserve_precision=True)
    for tag, implementation in implementations.items():
        print(f"  [fallback-compile] {tag}: {implementation.noncomparable_reason}")
    implementations.clear()
    implementations[f"{TORCH_COMPILE_TAG}(fallback-compile)"] = compiled
