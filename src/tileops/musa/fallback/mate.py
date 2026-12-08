"""Keep usable MATE baselines and replace unavailable wrapper calls during evaluation."""

from dataclasses import replace
from functools import wraps
from inspect import signature
from sys import modules
from traceback import walk_tb

from benchmarks import baselines
from benchmarks.api import Implementation
from benchmarks.timing import bench_device
from tileops.musa.compat.baselines import resolve_name
from tileops.musa.compat.mate_compat import import_mate_wrapper

_LIBRARIES = {"fa3", "flash-attn", "flashinfer", "flashmla", "deepgemm"}
_PROVIDERS = {
    "flash_attn_3",
    "flash_attn_interface",
    "flashinfer",
    "flash_mla",
    "deep_gemm",
    "mate",
}
_FLASHMLA = "v1.attention.ops.flashmla"
_MATE_DEPENDENCIES = {"tilekernels", "vllm", "vllm(musa)"}


class UnavailableBenchmarkError(Exception):
    def __init__(self, tag, reason):
        super().__init__(reason)
        self.tag = tag


class _UnavailableEntryError(Exception):
    pass


def _unsupported(error):
    if isinstance(error, _UnavailableEntryError):
        return True
    text = str(error)
    provider = any(
        frame.f_globals.get("__name__", "").partition(".")[0] in _PROVIDERS
        for frame, _ in walk_tb(error.__traceback__)
    )
    if isinstance(error, TypeError) and "unexpected keyword argument" in text:
        return provider or any(
            f"{name}(" in text
            for name in (
                "flash_attn_func",
                "flash_attn_varlen_func",
                "flash_attn_with_kvcache",
                "flash_mla_with_kvcache",
                "flash_mla_sparse_fwd",
            )
        )
    return provider and (
        isinstance(error, (TypeError, ValueError, NotImplementedError, AssertionError))
        or any(
            fragment in text.lower()
            for fragment in (
                "not supported",
                "unsupported",
                "only support",
                "expects",
                "failed to download kernel map",
                "check failed:",
                "no available kernel",
                "tl_enable_fma_contraction",
            )
        )
    )


def _missing(entry, error=None):
    def unavailable(*args, **kwargs):
        raise _UnavailableEntryError(f"{entry}: {error or 'wrapper does not export this entry'}")

    class UnavailableWrapper:
        """Let the benchmark register its tag; never produce output or a timing sample."""

        def __init__(self, *args, **kwargs):
            pass

        def plan(self, *args, **kwargs):
            pass

        run = staticmethod(unavailable)

    if entry == "flashinfer.mla.BatchMLAPagedAttentionWrapper":

        class UnavailablePagedMLA(UnavailableWrapper):
            def run(self, *args, ckv_scale=None, **kwargs):
                return unavailable()

        return UnavailablePagedMLA
    return UnavailableWrapper if entry.endswith("Wrapper") else unavailable


class _Module:
    def __init__(self, name, module, import_error):
        self.name = name
        self.module = module
        self.import_error = import_error

    def __getattr__(self, name):
        target = resolve_name(self.module, name)
        if target is None:
            return _missing(f"{self.name}.{name}", self.import_error)
        return target


def _module(name, library, package=None):
    if library not in _LIBRARIES:
        return baselines.baseline_module(name, library, package)
    reason = baselines._unavailable(name, library, package)
    if reason is not None:
        return _Module(name, None, reason)
    try:
        module = baselines._import_baseline_module(name)
    except ImportError as exc:
        return _Module(name, None, str(exc))
    return _Module(name, module, None)


class _Plan:
    def __init__(self, patch):
        self.omitted = {}
        self.patch = patch

    def optional(self, module, library, *names):
        if library not in _LIBRARIES:
            return baselines.optional_baseline(module, library, *names)
        provider = _module(module, library)
        entries = tuple(getattr(provider, name) for name in names)
        return entries[0] if len(entries) == 1 else entries if names else provider

    def module(self, name, library, package=None):
        provider = _module(name, library, package)
        if name != "flashinfer":
            return provider
        run = provider.bmm_fp8

        @wraps(run)
        def bmm_fp8(*args, **kwargs):
            try:
                return run(*args, **kwargs)
            except Exception as exc:
                if not _unsupported(exc):
                    raise
                self.omitted["flashinfer-bmm-fp8"] = str(exc).splitlines()[0]
                raise RuntimeError(str(exc)) from exc

        provider.bmm_fp8 = bmm_fp8
        return provider

    def prepare(self, implementations):
        if "fa3" in implementations and (artifacts := modules.get("mate.artifacts")) is not None:
            download = artifacts.download_file

            @wraps(download)
            def download_once(source, destination, retries=4, delay=5, timeout=300):
                if "/flash_attention/" in str(source):
                    retries = 1
                return download(source, destination, retries=retries, delay=delay, timeout=timeout)

            self.patch.setattr(artifacts, "download_file", download_once)
        for tag, reason in self.omitted.items():
            print(f"  [fallback] {tag}: {reason}")
        for tag, implementation in implementations.items():
            library = "flashinfer" if tag.startswith("flashinfer-") else tag
            if library not in _LIBRARIES and tag not in _MATE_DEPENDENCIES:
                continue
            if isinstance(implementation, Implementation):
                implementations[tag] = replace(
                    implementation, run=_checked(tag, implementation.run)
                )
            else:
                implementations[tag] = _checked(tag, implementation)
        return self.omitted


def incompatible_result(error, implementations):
    tag, _, reason = str(error).partition(": ")
    library = "flashinfer" if tag.startswith("flashinfer-") else tag
    if (
        tag in implementations
        and library in _LIBRARIES
        and reason.startswith(("shape mismatch:", "dtype mismatch:"))
    ):
        return tag
    return None


def _checked(tag, run):
    @wraps(run)
    def checked(*args, **kwargs):
        try:
            return run(*args, **kwargs)
        except Exception as exc:
            if (
                tag not in _MATE_DEPENDENCIES or isinstance(exc, _UnavailableEntryError)
            ) and _unsupported(exc):
                raise UnavailableBenchmarkError(tag, str(exc).splitlines()[0]) from exc
            raise

    return checked


def _entry(module, library, name):
    return getattr(_module(module, library), name)


def _flashinfer_op(name, module=""):
    run = _entry(f"flashinfer.{module}" if module else "flashinfer", "flashinfer", name)
    if name != "rmsnorm" or module:
        return run

    @wraps(run)
    def rmsnorm(input, weight, eps=1e-6, out=None, enable_pdl=None):
        import torch
        from tilelang import tvm

        byte_limit = 1 << 31
        try:
            if input.ndim != 2 or input.nbytes <= byte_limit:
                return run(input, weight, eps, out=out, enable_pdl=enable_pdl)
            rows_per_call = byte_limit // (input.shape[1] * input.element_size())
            if out is None:
                out = torch.empty_like(input)
            for start in range(0, input.shape[0], rows_per_call):
                stop = start + rows_per_call
                run(input[start:stop], weight, eps, out=out[start:stop], enable_pdl=enable_pdl)
        except tvm.error.InternalError as exc:
            if "Failed to set the allowed dynamic shared memory size" not in str(exc):
                raise
            raise _UnavailableEntryError(f"FlashInfer RMSNorm: {exc}") from exc
        return out

    return rmsnorm


def _deepgemm_op(name):
    run = _entry(baselines._deepgemm_module_name(), "deepgemm", name)
    mate_mqa_signature = name == "fp8_fp4_mqa_logits" and tuple(signature(run).parameters)[5:7] == (
        "clean_logits",
        "max_seqlen_k",
    )

    @wraps(run)
    def checked(*args, **kwargs):
        if mate_mqa_signature and len(args) == 6 and type(args[5]) is int:
            kwargs = {**kwargs, "clean_logits": False, "max_seqlen_k": args[5]}
            args = args[:5]
        try:
            return run(*args, **kwargs)
        except _UnavailableEntryError:
            raise
        except Exception as exc:
            if _unsupported(exc):
                raise _UnavailableEntryError(f"DeepGEMM {name}: {exc}") from exc
            raise

    return checked


def _vllm_op(name, module="_custom_ops"):
    if (module, name) == ("vllm_flash_attn.flash_attn_interface", "flash_attn_varlen_func"):
        return _missing(f"vllm.{module}.{name}", "MATE does not export this vLLM FA3 interface")
    if module != _FLASHMLA:
        return baselines.vllm_op(name, module)
    try:
        wrapper = import_mate_wrapper("flash_mla", bench_device())
    except ImportError as exc:
        wrapper = None
        reason = str(exc)
    else:
        reason = None
    if name == "is_flashmla_dense_supported":
        import torch

        supported = wrapper is not None and torch.musa.get_device_capability(bench_device()) == (
            3,
            1,
        )
        return lambda: (supported, None)
    target = resolve_name(wrapper, name)
    if target is not None:
        return target
    if name == "get_mla_metadata":
        return lambda *args, **kwargs: (None, None)
    return _missing(f"flash_mla.{name}", reason)


def install(module, patch):
    plan = _Plan(patch)
    name = module.__name__.rpartition(".")[2]
    adapters = {
        "flashinfer_op": _flashinfer_op,
        "baseline_module": plan.module if name == "bench_bmm" else _module,
        "optional_baseline": plan.optional,
        "deepgemm_op": _deepgemm_op,
        "deepgemm_module": lambda: _module(baselines._deepgemm_module_name(), "deepgemm"),
    }
    if name in {"bench_gqa", "bench_mla", "bench_dsa_paged", "bench_dsa_decode"}:
        adapters["vllm_op"] = _vllm_op
    if name == "bench_gqa":
        setup = module._fa3_gqa_bwd

        def fa3_gqa_bwd(workload, inputs):
            provider = _module("flash_attn_interface", "fa3")
            if resolve_name(provider.module, "_flash_attn_backward") is None:
                return provider._flash_attn_backward
            return setup(workload, inputs)

        patch.setattr(module, "_fa3_gqa_bwd", fa3_gqa_bwd)
    installed = False
    for name, adapter in adapters.items():
        if getattr(module, name, None) is getattr(baselines, name):
            patch.setattr(module, name, adapter)
            installed = True
    if (
        hasattr(module, "flashinfer_experts")
        and resolve_name(_module("flashinfer", "flashinfer").module, "fused_moe.cutlass_fused_moe")
        is None
    ):
        patch.setattr(
            module,
            "flashinfer_experts",
            lambda *args, **kwargs: _missing("flashinfer.fused_moe.cutlass_fused_moe"),
        )
        installed = True
    return plan if installed else None
