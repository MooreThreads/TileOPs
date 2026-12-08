"""MUSA-only KDA rollback baseline and case-scoped correctness oracles."""

from functools import partial
from importlib import import_module

import torch
from torch._dynamo.exc import BackendCompilerFailed, TorchDynamoException
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from benchmarks import api as bench
from benchmarks.baselines import FLA_TAG, compiled_reference, private_inputs
from workloads.linear_attention.common import read_states, sequences, write_states
from workloads.linear_attention.kda import kda_ref

_SLOW_FP64_ORACLE_CASES = frozenset(
    {
        "kda-tp1-16384-bfloat16",
        "kda-tp1-16x8192-bfloat16",
        "kda-tp1-4x8192-bfloat16",
        "kda-tp1-65536-bfloat16",
        "kda-tp2-65536-bfloat16",
        "kda-tp4-65536-bfloat16",
        "kda-tp8-65536-bfloat16",
        "kimi-k3-tp1-mixed8k-bfloat16",
        "kimi-k3-tp1-s16384-bfloat16",
        "kimi-k3-tp2-s32768-bfloat16",
        "kimi-k3-tp4-s65536-bfloat16",
        "kimi-k3-tp8-s131072-bfloat16",
        "kl48-tp1-s16384-bfloat16",
        "kl48-tp2-s32768-bfloat16",
        "kl48-tp4-s65536-bfloat16",
        "kl48-tp8-s131072-bfloat16",
    }
)


def _rollback_ref(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    cu_seqlens_cpu,
    a_log,
    dt_bias,
    state_indices,
    num_accepted_tokens,
    **flags,
):
    rows, starts, lengths = sequences(q, cu_seqlens, cu_seqlens_cpu)
    slots = state_indices.long()
    first = slots.gather(1, (num_accepted_tokens.long() - 1)[:, None]).flatten()
    state = read_states(initial_state, first)
    pool = initial_state.clone()
    output = torch.zeros_like(v)
    for token in range(max(lengths, default=0)):
        live = [index for index, length in enumerate(lengths) if length > token]
        indices, batch_rows, positions = (
            torch.tensor(values, dtype=torch.long, device=q.device)
            for values in (
                live,
                [rows[index] for index in live],
                [starts[index] + token for index in live],
            )
        )
        one_token = tuple(tensor[batch_rows, positions][:, None] for tensor in (q, k, v, g, beta))
        out, states = kda_ref(
            *one_token,
            state[indices],
            a_log=a_log,
            dt_bias=dt_bias,
            **flags,
        )
        active = first[indices] >= 0
        state[indices] = states
        output[batch_rows, positions] = out[:, 0].masked_fill(~active[:, None, None], 0)
        targets = slots[indices, token].masked_fill(~active, -1)
        write_states(pool, targets, states)
    return output, pool


def _reference(params):
    return partial(
        _rollback_ref,
        scale=params["scale"],
        raw_gate=params["use_gate_in_kernel"],
        lower_bound=params["lower_bound"],
        beta_sigmoid=params["use_beta_sigmoid_in_kernel"],
        allow_neg_eigval=params["allow_neg_eigval"],
        l2norm=params["use_qk_l2norm_in_kernel"],
        state_v_first=params["state_v_first"],
    )


def _cpu_oracle(reference, *, max_threads=None):
    def oracle(*inputs):
        device = inputs[0].device
        cpu_inputs = tuple(
            value.cpu() if isinstance(value, torch.Tensor) else value for value in inputs
        )
        threads = torch.get_num_threads() if max_threads is not None else None
        limit_threads = threads is not None and threads > max_threads
        if limit_threads:
            torch.set_num_threads(max_threads)
        try:
            output, state = reference(*cpu_inputs)
        finally:
            if limit_threads:
                torch.set_num_threads(threads)
        return output.to(device), state.to(device)

    return oracle


class _FLAUnavailableError(Exception):
    pass


def _fla_baseline(case, params):
    if bool((case.inputs[10] < 0).any()):
        raise _FLAUnavailableError("FLA rollback does not guard negative state slots")
    try:
        fused_recurrent = import_module("fla.ops.kda.fused_recurrent").fused_recurrent_kda_fwd
    except (ImportError, AttributeError) as exc:
        raise _FLAUnavailableError(str(exc)) from exc

    def run(q, k, v, g, beta, pool, cu, _cu_cpu, a_log, dt_bias, slots, accepted):
        try:
            return fused_recurrent(
                q,
                k,
                v,
                g,
                beta,
                A_log=a_log,
                dt_bias=dt_bias,
                scale=params["scale"],
                initial_state=pool,
                use_qk_l2norm_in_kernel=params["use_qk_l2norm_in_kernel"],
                use_gate_in_kernel=params["use_gate_in_kernel"],
                use_beta_sigmoid_in_kernel=params["use_beta_sigmoid_in_kernel"],
                allow_neg_eigval=params["allow_neg_eigval"],
                lower_bound=params["lower_bound"],
                state_v_first=params["state_v_first"],
                cu_seqlens=cu,
                ssm_state_indices=slots,
                num_accepted_tokens=accepted,
            )
        except (CompilationError, OutOfResources) as exc:
            raise _FLAUnavailableError(str(exc)) from exc

    return private_inputs(run, case.inputs, 5)


def _torch_fallback(compare, runner, reference):
    tag = "torch(fallback-compile)"
    compiled = compiled_reference(reference, preserve_precision=True)
    try:
        return compare(runner, {tag: compiled})
    except (BackendCompilerFailed, TorchDynamoException) as exc:
        reason = str(exc)
    except AssertionError as exc:
        message = str(exc)
        if not message.startswith(f"{tag}: {bench.TORCH_COMPILE_TAG}:"):
            raise
        reason = message
    print(f"  [fallback-ref] KDA rollback: {reason.splitlines()[0]}")
    return compare(runner, {"torch(fallback-ref)": reference})


def install(patch):
    original = bench.Runner.compare

    def compare(runner, implementations):
        case = runner.case
        if type(runner.op).__name__ != "KDAFwdOp":
            return original(runner, implementations)
        if case.id in _SLOW_FP64_ORACLE_CASES:
            with type(patch).context() as scoped:
                scoped.setitem(
                    case.__dict__, "reference", _cpu_oracle(case.reference, max_threads=2)
                )
                return original(runner, implementations)
        if implementations or case.inputs[11] is None:
            return original(runner, implementations)

        params = case.params
        reference = _reference(params)
        with type(patch).context() as scoped:
            scoped.setitem(case.__dict__, "reference", _cpu_oracle(reference))
            try:
                return original(runner, {FLA_TAG: _fla_baseline(case, params)})
            except _FLAUnavailableError as exc:
                print(f"  [fallback] KDA rollback FLA: {exc}")
            return _torch_fallback(original, runner, reference)

    patch.setattr(bench.Runner, "compare", compare)
