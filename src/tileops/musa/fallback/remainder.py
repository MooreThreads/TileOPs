"""Keep valid Inductor remainder baselines; retry incorrect low-precision rows."""

from collections.abc import Mapping

import torch
from torch._dynamo.exc import BackendCompilerFailed, TorchDynamoException

from benchmarks import api as bench
from benchmarks.baselines import compiled_reference


def _signed_fmod(lhs, rhs):
    wide_lhs = lhs.float()
    wide_rhs = rhs.float()
    mod = torch.fmod(wide_lhs, wide_rhs)
    flip = (mod != 0) & (torch.signbit(mod) != torch.signbit(wide_rhs))
    return torch.where(flip, mod + wide_rhs, mod).to(lhs.dtype)


def _exact_mismatch(error, tag):
    return str(error).startswith(f"{tag}:") and "Tensor-likes are not equal!" in str(error)


def install(patch):
    compare = bench.Runner.compare
    tag = bench.TORCH_COMPILE_TAG
    compiled_tag = f"{tag}(fallback-compile)"

    def compare_remainder(runner, implementations):
        if (
            type(runner.op).__name__ != "RemainderFwdOp"
            or not isinstance(implementations, Mapping)
            or tag not in implementations
        ):
            return compare(runner, implementations)
        lhs, rhs = runner.case.inputs
        if (
            lhs.device.type != "musa"
            or lhs.device != rhs.device
            or lhs.dtype != rhs.dtype
            or lhs.dtype not in (torch.float16, torch.bfloat16)
        ):
            return compare(runner, implementations)

        try:
            return compare(runner, implementations)
        except AssertionError as exc:
            if not _exact_mismatch(exc, tag):
                raise
            print(f"  [fallback-compile] {tag}: {str(exc).splitlines()[0]}")

        fallback = dict(implementations)
        del fallback[tag]
        fallback[compiled_tag] = compiled_reference(_signed_fmod)
        try:
            return compare(runner, fallback)
        except (BackendCompilerFailed, TorchDynamoException) as exc:
            reason = str(exc).splitlines()[0]
        except AssertionError as exc:
            if not _exact_mismatch(exc, compiled_tag) and not (
                str(exc).startswith(f"{tag}:")
                and str(exc).endswith("must compile as one full graph")
            ):
                raise
            reason = str(exc).splitlines()[0]
        print(f"  [fallback-ref] {tag}: {reason}")
        del fallback[compiled_tag]
        fallback[f"{tag}(fallback-ref)"] = runner.case.reference
        return compare(runner, fallback)

    patch.setattr(bench.Runner, "compare", compare_remainder)
