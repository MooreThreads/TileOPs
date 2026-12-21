"""Run TileKernels' unquantized SwiGLU on MUSA without its optional PTX prefetch hint."""

from dataclasses import replace
from functools import cache, wraps
from importlib import import_module

import tilelang
from tvm import tirx

from tileops._kernels.build_target import current_target, target_cache


def without_cuda_prefetch(prim, prefetch_source):
    """Remove only the imported prefetch helper and its calls from a fresh TIR body."""
    removed = {"source": 0, "calls": 0}

    def rewrite(node):
        if (
            isinstance(node, tirx.Call)
            and node.op.name == "tirx.call_extern"
            and isinstance(node.args[0], tirx.StringImm)
            and node.args[0].value == "tk_prefetch_l2"
        ):
            removed["calls"] += 1
            return tirx.IntImm(node.dtype, 0)
        if isinstance(node, tirx.SBlock):
            source = node.annotations.get("pragma_import_c")
            if source is not None:
                text = source.value if isinstance(source, tirx.StringImm) else str(source)
                if text.strip() == prefetch_source.strip():
                    annotations = dict(node.annotations)
                    del annotations["pragma_import_c"]
                    removed["source"] += 1
                    return tirx.SBlock(
                        node.iter_vars,
                        node.reads,
                        node.writes,
                        node.name_hint,
                        node.body,
                        node.init,
                        node.alloc_buffers,
                        node.match_buffers,
                        annotations,
                        getattr(node, "span", None),
                    )
        return None

    body = tirx.stmt_functor.ir_transform(prim.body, None, rewrite)
    if removed["source"] != 1 or not removed["calls"]:
        raise RuntimeError("TileKernels SwiGLU prefetch structure changed; review the MUSA adapter")
    return prim.with_body(body)


@cache
def install():
    """Replace the MUSA builder, retaining the original builder and source for CUDA."""
    source = import_module("tile_kernels.quant.swiglu_forward_cuda")
    entry = import_module("tile_kernels.quant.swiglu_forward_kernel")
    original = source.get_swiglu_forward_and_per_token_cast_kernel_cuda
    prefetch_source = source.PREFETCH_SOURCE
    if "prefetch.global.L2" not in prefetch_source or "tk_prefetch_l2" not in prefetch_source:
        raise RuntimeError("TileKernels SwiGLU prefetch source changed; review the MUSA adapter")
    musa = replace(original, target="musa")

    @wraps(original.func.orig_func)
    @target_cache(maxsize=64)
    def build(*args, **kwargs):
        options = original.signature.bind(*args, **kwargs).arguments
        if current_target().kind != "musa" or options["out_config"].with_sf:
            return original(*args, **kwargs)
        prim = without_cuda_prefetch(musa.get_tir(*args, **kwargs), prefetch_source)
        return tilelang.compile(
            prim,
            out_idx=musa.out_idx,
            target="musa",
            target_host=musa.target_host,
            execution_backend=musa.execution_backend,
            pass_configs=musa.pass_configs,
            compile_flags=musa.compile_flags,
        )

    entry.get_swiglu_forward_and_per_token_cast_kernel_cuda = build
