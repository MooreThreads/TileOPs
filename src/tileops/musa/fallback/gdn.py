"""MUSA GDN baseline adapters and case-local numerical fallback."""

import math
import signal
import threading

import torch
from torch._dynamo.exc import BackendCompilerFailed, Unsupported, UserError
from torch.overrides import TorchFunctionMode

from benchmarks import api as bench
from benchmarks import baselines
from tileops.musa.compat.mate_compat import import_mate_wrapper
from tileops.musa.fallback.mate import _flashinfer_op, _UnavailableEntryError
from tileops.musa.kernels.linear_attention.float64_bmm import float64_bmm_kernel

_PREFILL = ("gdn_prefill.chunk_gated_delta_rule", "")
_DECODE = ("gated_delta_rule_decode_pretranspose", "gdn_decode")
_SIGNED_OFFSET_LIMIT = (1 << 31) - 1
_NUMERICAL_FAILURES = ("Tensor-likes are not close!", "normalized squared error:")
_COMPILE_TIMEOUT_SECONDS = 30.0


class _GDNCompileUnavailableError(Exception):
    pass


class _GDNCompileTimeoutError(BaseException):
    """Unwind the first call without Dynamo wrapping the deadline as a compiler error."""


class _PrefillFP64Matmul(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.matmul:
            left, right = args
            if (
                left.device.type == right.device.type == "musa"
                and left.dtype == right.dtype == torch.float64
                and left.ndim >= 3
                and left.shape[:-2] == right.shape[:-2]
            ):
                batch_shape = left.shape[:-2]
                batch = math.prod(batch_shape)
                rows, reduction = left.shape[-2:]
                columns = right.shape[-1]
                output = left.new_empty((batch, rows, columns))
                float64_bmm_kernel(batch, rows, reduction, columns)(
                    left.contiguous().view(batch, rows, reduction),
                    right.contiguous().view(batch, reduction, columns),
                    output,
                )
                return output.view(*batch_shape, rows, columns)
        return func(*args, **(kwargs or {}))


def _copy_tokens(destination, source):
    row_bytes = max(
        source.stride(0) * source.element_size(),
        destination.stride(0) * destination.element_size(),
    )
    rows = max(1, _SIGNED_OFFSET_LIMIT // row_bytes)
    for start in range(0, source.shape[0], rows):
        stop = start + rows
        destination[start:stop].copy_(source[start:stop])


def _packed_heads(tensor, heads):
    view = tensor[:, heads]
    packed = torch.empty_like(view, memory_format=torch.contiguous_format)
    _copy_tokens(packed, view)
    return packed


def _prefill(
    q,
    k,
    v,
    *,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    cu_seqlens,
    use_qk_l2norm_in_kernel,
):
    try:
        native_prefill = import_mate_wrapper("mate.gdn_prefill", q.device).chunk_gated_delta_rule
    except ImportError as exc:
        raise _UnavailableEntryError(f"MATE GDN prefill: {exc}") from exc

    options = dict(
        scale=scale,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_log_space=False,
    )
    key_heads = k.shape[1]
    if v.nbytes <= _SIGNED_OFFSET_LIMIT:
        if use_qk_l2norm_in_kernel:
            q, k = q.clone(), k.clone()
        return native_prefill(q, k, v, g=g, beta=beta, initial_state=initial_state, **options)

    group = v.shape[1] // key_heads
    if not group or v.shape[1] % key_heads or q.shape[1] != key_heads:
        raise _UnavailableEntryError("MATE GDN cannot split this head layout")
    groups_per_launch = _SIGNED_OFFSET_LIMIT // (v.nbytes // key_heads)
    if not groups_per_launch:
        raise _UnavailableEntryError("one GDN key group exceeds MATE's signed byte offsets")
    output = torch.empty_like(v)
    final = None
    for start in range(0, key_heads, groups_per_launch):
        stop = min(start + groups_per_launch, key_heads)
        key_slice = slice(start, stop)
        value_slice = slice(start * group, stop * group)
        result, state = native_prefill(
            _packed_heads(q, key_slice),
            _packed_heads(k, key_slice),
            _packed_heads(v, value_slice),
            g=g[:, value_slice].contiguous(),
            beta=beta[:, value_slice].contiguous(),
            initial_state=(
                None if initial_state is None else initial_state[:, value_slice].contiguous()
            ),
            **options,
        )
        _copy_tokens(output[:, value_slice], result)
        if state is not None:
            if final is None:
                final = state.new_empty((state.shape[0], v.shape[1], *state.shape[2:]))
            final[:, value_slice].copy_(state)
    return output, final


def _decode(q, k, v, state, A_log, a, dt_bias, b, *, scale, use_qk_l2norm):
    try:
        native_decode = import_mate_wrapper("mate.gdn_decode", q.device).gated_delta_rule_decode
    except ImportError as exc:
        raise _UnavailableEntryError(f"MATE GDN decode: {exc}") from exc

    output, final = native_decode(
        q=q,
        k=k,
        v=v,
        state=state,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
    )
    return (output.unsqueeze(1) if output.ndim == 3 else output), final


def _compiled_prefill(reference):
    compiled = baselines.compiled_reference(reference, preserve_precision=True)
    first_call = True

    def timeout_handler(_signum, _frame):
        raise _GDNCompileTimeoutError(f"first compiled call exceeded {_COMPILE_TIMEOUT_SECONDS:g}s")

    def run(*inputs):
        nonlocal first_call
        try:
            use_deadline = (
                first_call
                and threading.current_thread() is threading.main_thread()
                and not any(signal.getitimer(signal.ITIMER_REAL))
            )
            first_call = False
            if not use_deadline:
                return compiled(*inputs)

            previous_handler = signal.signal(signal.SIGALRM, timeout_handler)
            try:
                signal.setitimer(signal.ITIMER_REAL, _COMPILE_TIMEOUT_SECONDS)
                return compiled(*inputs)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                signal.signal(signal.SIGALRM, previous_handler)
        except _GDNCompileTimeoutError as exc:
            raise _GDNCompileUnavailableError(str(exc)) from exc
        except (BackendCompilerFailed, Unsupported, RecursionError) as exc:
            reason = str(exc).split("\n", 1)[0]
            raise _GDNCompileUnavailableError(f"{type(exc).__name__}: {reason}") from exc
        except AssertionError as exc:
            cause = exc.__cause__
            if not isinstance(cause, (Unsupported, UserError)):
                raise
            raise _GDNCompileUnavailableError(str(cause).split("\n", 1)[0]) from exc

    return run


def _eager_prefill(reference):
    def run(*inputs):
        with _PrefillFP64Matmul():
            return reference(*inputs)

    return run


def _is_prefill(inputs):
    return inputs[0].shape[1] > 1 and inputs[11] is None


def _verify_with_prefill_fallback(verify, runner, plan):
    tag = baselines.FLASHINFER_TAG
    inputs = runner.case.inputs
    reference = runner.case.reference
    if tag not in plan or not _is_prefill(inputs) or reference is None:
        return verify(runner, plan)

    try:
        return verify(runner, plan)
    except AssertionError as exc:
        failed_tag, _, reason = str(exc).partition(": ")
        if failed_tag != tag or not reason.startswith(_NUMERICAL_FAILURES):
            raise
        print(f"  [fallback] {tag}: {reason.splitlines()[0]}")

    del plan[tag]
    compiled_tag = f"{tag}(fallback-compile)"
    plan[compiled_tag] = bench.Implementation(run=_compiled_prefill(reference))
    try:
        return verify(runner, plan)
    except _GDNCompileUnavailableError as exc:
        print(f"  [fallback-ref] {tag}: {exc}")

    del plan[compiled_tag]
    plan[f"{tag}(fallback-ref)"] = bench.Implementation(run=_eager_prefill(reference))
    return verify(runner, plan)


def install(module, patch):
    """Bridge only the missing FlashInfer GDN entries on this benchmark module."""
    resolve = module.flashinfer_op
    if resolve is baselines.flashinfer_op:
        resolve = _flashinfer_op

    def flashinfer_op(name, submodule=""):
        entry = (name, submodule)
        if entry not in (_PREFILL, _DECODE):
            return resolve(name, submodule)
        return _prefill if entry == _PREFILL else _decode

    patch.setattr(module, "flashinfer_op", flashinfer_op)
    verify = bench.Runner._verify

    def verify_with_fallback(runner, plan):
        return _verify_with_prefill_fallback(verify, runner, plan)

    patch.setattr(bench.Runner, "_verify", verify_with_fallback)
    verify_outputs = bench.verify

    def verify_prefill_outputs(reference, inputs, **options):
        if reference is not None and _is_prefill(inputs):
            reference = _eager_prefill(reference)
        return verify_outputs(reference, inputs, **options)

    patch.setattr(bench, "verify", verify_prefill_outputs)
