"""Replace selected benchmark baselines on MUSA with PyTorch references."""

from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace

from torch._dynamo.exc import BackendCompilerFailed, TorchDynamoException, UserError
from torch._inductor.exc import LoweringException

from benchmarks import api as bench
from benchmarks.baselines import compiled_reference
from tileops.backend import OpNotAvailableError
from tileops.musa.fallback import mate
from workloads.numerics import Request, verify

_QUACK_MODULES = {
    "bench_bmm",
    "bench_fused_moe",
    "bench_gemm",
    "bench_grouped_gemm",
    "bench_norm",
    "bench_softmax",
}
_HADAMARD = {"fast-hadamard-transform", "hadacore"}
_FALLBACK_TAGS = _HADAMARD | {
    "cublaslt-best",
    "cudnn",
    "deepspeed",
    "marlin-fp16",
    "marlin-fp32",
    "quack",
}
_MXFP4_DIAGNOSTIC = "moe-grouped-gemm-fp8"
_VLLM_CUSTOM_OP_BENCHMARKS = {
    "bench_fused_qk_norm_rope",
    "bench_fused_topk",
    "bench_norm",
    "bench_int8_quant_per_channel",
    "bench_int8_quant_per_tensor",
    "bench_smooth_quant",
    "bench_rope",
    "bench_gemm",
    "bench_mla_cache_write",
    "bench_mamba",
    "bench_paged_cache_write",
}


def _unresolved(*args, **kwargs):
    raise RuntimeError("MUSA fallback baseline was not replaced before evaluation")


def _resolve_fallback(*args, **kwargs):
    return _unresolved


def _cublaslt_best(_activation, _weight, bias=None, *, trans_a, trans_b, out_dtype=None):
    if trans_a or (out_dtype is not None and bias is not None):
        return None
    return _unresolved


class _MXFP4BaselineUnavailableError(Exception):
    pass


def _optional_mxfp4_diagnostic(implementation):
    def run(*args, **kwargs):
        try:
            return implementation.run(*args, **kwargs)
        except OpNotAvailableError as exc:
            raise _MXFP4BaselineUnavailableError(_MXFP4_DIAGNOSTIC, str(exc)) from exc

    return replace(implementation, run=run)


def _optional_mxfp4_torch_compile(compiled):
    def run(*args, **kwargs):
        try:
            return compiled(*args, **kwargs)
        except AssertionError as exc:
            error = exc.__cause__
            if not isinstance(
                error, UserError
            ) or "Could not guard on data-dependent expression" not in str(error):
                raise
            raise _MXFP4BaselineUnavailableError(
                bench.TORCH_COMPILE_TAG, str(error).splitlines()[0]
            ) from exc
        except BackendCompilerFailed as exc:
            lowering = exc.inner_exception
            if not isinstance(lowering, LoweringException) or not str(lowering).startswith(
                "GuardOnDataDependentSymNode:"
            ):
                raise
            raise _MXFP4BaselineUnavailableError(
                bench.TORCH_COMPILE_TAG, str(lowering).splitlines()[0]
            ) from exc

    return run


def _cudnn_pool(
    kind,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    *,
    count_include_pad,
    dilation,
    divisor_override,
    return_indices=False,
):
    if return_indices or any(step != 1 for step in dilation):
        return None
    if kind == "avg" and divisor_override is not None:
        return None
    return _unresolved


def _marlin(m, n, k, group_size, use_fp32_reduce, *inputs):
    if group_size not in (32, 64, 128) or n <= 0 or n % 64 or k <= 0 or k % 128 or k % group_size:
        raise ValueError("outside the Marlin W4A16 shape and group-size domain")
    if not use_fp32_reduce:
        return _unresolved, inputs
    from tileops.musa.vendor.vllm_w4a16 import prepare_w4a16

    return prepare_w4a16(*inputs, group_size)


def _compiled_or_eager(case, tags, implementations):
    reference = case.reference
    compiled = compiled_reference(reference, preserve_precision=True)
    eager = implementations.get("torch-ref")
    if (
        isinstance(eager, bench.Implementation)
        and eager.reset is not None
        and eager.args is not None
        and len(eager.args) == len(case.inputs)
    ):
        eager = replace(eager, run=reference, noncomparable_reason=None)
        implementation = replace(eager, run=compiled)
    else:
        eager = reference
        implementation = None
    request = (
        Request(compiled, implementation.args, implementation.reset, preserve_inputs=True)
        if implementation is not None
        else Request(compiled, case.inputs, preserve_inputs=True)
    )
    label = f"{tags[0]}(fallback-compile)"
    try:
        verify(
            reference,
            case.inputs,
            evidence=case.verification,
            requests={label: request},
        )
    except (BackendCompilerFailed, TorchDynamoException) as exc:
        reason = str(exc).splitlines()[0]
    except (AssertionError, ValueError) as exc:
        if not str(exc).startswith(f"{label}:"):
            raise
        reason = str(exc).splitlines()[0]
    else:
        return "fallback-compile", implementation or compiled
    print(f"  [fallback-ref] {', '.join(tags)}: {reason}")
    return "fallback-ref", eager


def install(module, patch):
    """Intercept only the providers selected by the unchanged benchmark."""
    name = module.__name__.rpartition(".")[2]
    if name in {"bench_block_index_prepare", "bench_relu_index_scores", "bench_gated_decode"}:
        from tileops.musa.fallback import decoder_benchmarks

        decoder_benchmarks.install(module, patch)
        return
    if name == "bench_kda":
        from tileops.musa.fallback import kda

        kda.install(patch)
    if name == "bench_elementwise":
        from tileops.musa.fallback import remainder

        remainder.install(patch)
    if name == "bench_moe_staged":
        from tileops.musa.fallback import moe_staged

        moe_staged.install(patch)
    legacy = name in _QUACK_MODULES | {
        "bench_pool",
        "bench_hadamard_transform",
        "bench_int4_quant_per_group",
    }
    mate_plan = mate.install(module, patch)
    if name == "bench_gdn":
        from tileops.musa.fallback import gdn

        gdn.install(module, patch)
    mxfp4 = name == "bench_moe_grouped_gemm_mxfp4"
    indexer_topk = name == "bench_topk_select"
    if (
        not legacy
        and mate_plan is None
        and not mxfp4
        and not indexer_topk
        and name not in _VLLM_CUSTOM_OP_BENCHMARKS
    ):
        return

    uses_vllm_musa = False
    fused_qk_norm_rope_selected = False
    ssd_scalar_dot = False
    vllm_fallback_reason = None
    vllm_musa_tag = "vllm-cuda" if name == "bench_int8_quant_per_channel" else "vllm"
    if indexer_topk:
        from tileops.musa.vendor.vllm_musa_indexer_topk import benchmark_row

        def resolve_topk(workload, starts, ends):
            nonlocal uses_vllm_musa, vllm_fallback_reason
            if (
                workload.kv_group != 1
                or bool(starts.any())
                or not module._fills_with_minus_one(workload, starts, ends)
            ):
                return None
            if workload.topk > 2048:
                vllm_fallback_reason = "vLLM MUSA staged radix selector supports at most 2048 keys"
                return _unresolved
            uses_vllm_musa = True
            return benchmark_row(workload, ends)

        patch.setattr(module, "_vllm_topk", resolve_topk)
    if name in _VLLM_CUSTOM_OP_BENCHMARKS and name != "bench_int8_quant_per_tensor":
        vllm_op = module.vllm_op

        def resolve_vllm(*args, **kwargs):
            nonlocal uses_vllm_musa, vllm_fallback_reason, fused_qk_norm_rope_selected
            if name == "bench_fused_qk_norm_rope" and args[0] == "fused_qk_norm_rope":
                from tileops.musa.vendor.vllm_qk_norm_rope import fused_qk_norm_rope

                fused_qk_norm_rope_selected = True
                return fused_qk_norm_rope
            run = vllm_op(*args, **kwargs)
            if run.__module__.startswith("tileops.musa.vendor.vllm_musa_"):
                uses_vllm_musa = True
            return run

        patch.setattr(module, "vllm_op", resolve_vllm)
        if name == "bench_fused_topk":
            from benchmarks import moe_baselines

            patch.setattr(moe_baselines, "vllm_op", resolve_vllm)

    if name == "bench_mla_cache_write":
        flashinfer_op = module.flashinfer_op

        def resolve_mla_cache_flashinfer(op_name, submodule=""):
            if op_name != "apply_rope_with_cos_sin_cache_inplace":
                return flashinfer_op(op_name, submodule)
            rotate = module.vllm_op("rotary_embedding")

            def rotate_cache_key(positions, _empty_query, key, head_size, table, neox):
                rotate(positions, key, None, head_size, table, neox)

            return rotate_cache_key

        patch.setattr(module, "flashinfer_op", resolve_mla_cache_flashinfer)

    if name == "bench_mamba":
        vllm_ssd = module._vllm_ssd

        def resolve_vllm_ssd(module_name, entry):
            run = vllm_ssd(module_name, entry)
            if (module_name, entry) != ("ssd_bmm", "_bmm_chunk_fwd"):
                return run

            def coupling(*args, **kwargs):
                return run(*args, scalar_dot=ssd_scalar_dot, **kwargs)

            return coupling

        patch.setattr(module, "_vllm_ssd", resolve_vllm_ssd)

    if name == "bench_int8_quant_per_tensor":
        run = module.vllm_op("scaled_int8_quant")
        uses_vllm_musa = run.__module__.startswith("tileops.musa.vendor.vllm_musa_")

    if name == "bench_fused_gated":
        baseline_module = module.baseline_module

        def resolve_module(*args, **kwargs):
            nonlocal uses_vllm_musa
            provider = baseline_module(*args, **kwargs)
            if args[0] == "vllm.model_executor.layers.activation":
                uses_vllm_musa = provider.__name__.startswith("tileops.musa.vendor.vllm_musa_")
            return provider

        patch.setattr(module, "baseline_module", resolve_module)

    if name in _QUACK_MODULES:
        patch.setattr(module, "quack_op", _resolve_fallback)
    if mxfp4:
        from tileops.musa.vendor.vllm_mxfp4 import prepare_matmul_ogs

        def resolve_matmul_ogs(case):
            activation, activation_scale, weights, weight_scale, metadata = case.inputs
            experts = weights.size(0)
            if case.arguments["layout"].kind == "masked":
                runs = [activation.size(1)] * experts
            else:
                runs = [0] * experts
                owner = 0
                for expert in module._row_experts(
                    case, metadata, activation.size(0), experts
                ).tolist():
                    owner = expert if expert < experts else owner
                    runs[owner] += 1
            run = prepare_matmul_ogs(activation, activation_scale, weights, weight_scale, runs)
            return bench.Implementation(run=run, args=())

        patch.setattr(module, "_marlin", _resolve_fallback)
        patch.setattr(module, "_matmul_ogs", resolve_matmul_ogs)
    if name == "bench_pool":
        patch.setattr(module, "cudnn_pool_fn", _cudnn_pool)
    elif name == "bench_gemm":
        patch.setattr(module, "cublaslt_best", _cublaslt_best)
        patch.setattr(module, "_prepare_marlin_w4a16_baseline", _marlin)

        def w4a8_unsupported_shape(n, k, group_size):
            if group_size != 128 or n % 128 or k % 256:
                return "outside the upstream CUTLASS W4A8 shape and group-size domain"
            return None

        def prepare_w4a8(*inputs_and_group_size):
            nonlocal vllm_fallback_reason
            vllm_fallback_reason = "vLLM CUTLASS W4A8 uses CUDA-only weight and scale layouts"
            return _unresolved, inputs_and_group_size[:-1]

        patch.setattr(module, "_vllm_w4a8_unsupported_reason", w4a8_unsupported_shape)
        patch.setattr(module, "_prepare_vllm_w4a8_baseline", prepare_w4a8)
    elif name == "bench_int4_quant_per_group":
        patch.setattr(module, "deepspeed_op", _resolve_fallback)
    elif name == "bench_hadamard_transform":
        patch.setattr(
            module,
            "baseline_module",
            lambda module_name, library: SimpleNamespace(
                hadamard_transform=_unresolved, hadamard_transform_20N=_unresolved
            ),
        )

    compare = bench.Runner.compare

    def compare_with_fallback(runner, implementations):
        nonlocal ssd_scalar_dot
        if isinstance(implementations, Mapping):
            implementations = dict(implementations)
            if mxfp4:
                from tileops.musa.fallback import moe_mxfp4

                implementations = moe_mxfp4.prepare(runner.case, implementations)
            gqa_eager_reason = None
            if name == "bench_gqa" and isinstance(runner.op, module.GQADenseFwdOp):
                from tileops.musa.fallback import gqa_dense_fwd

                gqa_eager_reason = gqa_dense_fwd.eager_reference_reason(runner.case.workload)
                if gqa_eager_reason is not None:
                    runner = bench.Runner(
                        runner.op, gqa_dense_fwd.with_bounded_reference(runner.case)
                    )
                    implementations["torch-ref"] = runner.case.reference
            elif name == "bench_gqa" and isinstance(runner.op, module.GQAVarlenFwdOp):
                from tileops.musa.fallback import gqa_varlen_fwd

                gqa_eager_reason = gqa_varlen_fwd.eager_reference_reason(runner.case.workload)
            if name == "bench_norm":
                from tileops.musa.fallback import ada_layer_norm

                ada_layer_norm.replace_noncomparable(runner, implementations)
            if name == "bench_mla" and isinstance(
                runner.op, (module.MLADenseBwdOp, module.MLAVarlenBwdOp)
            ):
                from tileops.musa.fallback import mla_dense_bwd, mla_varlen_bwd

                adapter = (
                    mla_dense_bwd if isinstance(runner.op, module.MLADenseBwdOp) else mla_varlen_bwd
                )
                provider = mate_plan.module("flash_attn_interface", "fa3").module
                implementations["fa3"] = adapter.adapt_fa3_backward(
                    provider, implementations["fa3"], runner.case.workload
                )
            composite_uses_musa_router = (
                name == "bench_fused_moe"
                and "vllm" in implementations
                and runner.op.num_expert_group == 1
            )
            if uses_vllm_musa or composite_uses_musa_router:
                implementations["vllm(musa)"] = implementations.pop(vllm_musa_tag)
            if name == "bench_gemm" and "marlin-fp32" in implementations:
                implementations["vllm"] = implementations.pop("marlin-fp32")
            tags = [tag for tag in implementations if legacy and tag in _FALLBACK_TAGS]
            if gqa_eager_reason is not None and bench.TORCH_COMPILE_TAG in implementations:
                tags.append(bench.TORCH_COMPILE_TAG)
            if fused_qk_norm_rope_selected:
                from tileops.musa.vendor.vllm_qk_norm_rope import supports

                if not supports(runner.op, runner.case.inputs):
                    print("  [fallback] vllm: upstream fused QK norm + RoPE has no verified layout")
                    tags.append("vllm")
            if vllm_fallback_reason is not None and "vllm" in implementations:
                print(f"  [fallback] vllm: {vllm_fallback_reason}")
                tags.append("vllm")
            if mxfp4 and "vllm" in implementations:
                print("  [fallback] vllm: Marlin MXFP4 has no MUSA equivalent")
                tags.append("vllm")
            if mxfp4 and _MXFP4_DIAGNOSTIC in implementations:
                implementations[_MXFP4_DIAGNOSTIC] = _optional_mxfp4_diagnostic(
                    implementations[_MXFP4_DIAGNOSTIC]
                )
            if mxfp4 and bench.TORCH_COMPILE_TAG in implementations:
                implementations[bench.TORCH_COMPILE_TAG] = _optional_mxfp4_torch_compile(
                    implementations[bench.TORCH_COMPILE_TAG]
                )
            if mate_plan is not None:
                tags.extend(mate_plan.prepare(implementations))
            if (
                name == "bench_gemm"
                and isinstance(runner.op, module.GEMMW4A8FwdOp)
                and not implementations
            ):
                tags.append("torch")
            fallback = None
            while True:
                if tags:
                    if fallback is None:
                        if gqa_eager_reason is None:
                            fallback = _compiled_or_eager(runner.case, tags, implementations)
                        else:
                            fallback = "fallback-ref", runner.case.reference
                    suffix, function = fallback
                    if gqa_eager_reason is not None:
                        print(f"  [fallback-ref] {', '.join(tags)}: {gqa_eager_reason}")
                    for tag in tags:
                        implementations.pop(tag, None)
                        implementations[f"{tag}({suffix})"] = function
                try:
                    reported = implementations
                    if (
                        name == "bench_fused_gated"
                        and isinstance(runner.op, module.SiLUAndMulFwdOp)
                        and "tilekernels" in implementations
                    ):
                        # Keep provider keys for fallback matching; report the MUSA hint policy.
                        reported = dict(implementations)
                        reported["tilekernels(musa-no-prefetch)"] = reported.pop("tilekernels")
                    return compare(runner, reported)
                except _MXFP4BaselineUnavailableError as exc:
                    tag, reason = exc.args
                    print(f"  [skip] {tag}: {reason}")
                    del implementations[tag]
                    tags = []
                except mate.UnavailableBenchmarkError as exc:
                    tag = exc.tag
                    if tag == "vllm(musa)":
                        implementations[vllm_musa_tag] = implementations.pop(tag)
                        tag = vllm_musa_tag
                    print(f"  [fallback] {tag}: {exc}")
                    tags = [tag]
                except AssertionError as exc:
                    tag = mate.incompatible_result(exc, implementations) if mate_plan else None
                    if (
                        name == "bench_mamba"
                        and isinstance(runner.op, module.SSDChunkCouplingFwdOp)
                        and "vllm" in implementations
                        and str(exc).startswith("vllm:")
                    ):
                        if not ssd_scalar_dot and "Tensor-likes are not close!" in str(exc):
                            print("  [retry] vllm: SSD coupling with FP32 scalar accumulation")
                            ssd_scalar_dot = True
                            tags = []
                            continue
                        tag = "vllm"
                    if tag is None:
                        raise
                    print(f"  [fallback] {exc}")
                    tags = [tag]
        return compare(runner, implementations)

    patch.setattr(bench.Runner, "compare", compare_with_fallback)

    if name == "bench_hyper_connection":
        from tileops.musa.fallback import decoder_benchmarks

        decoder_benchmarks.install(module, patch)
