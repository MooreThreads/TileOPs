"""Expose vLLM 0.34.0's Triton Kimi prefill through its FlashKDA ABI."""

from functools import cache

import torch

from tileops.musa.vendor.vllm_fla.kda import chunk_kda_with_fused_gate


def _fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    out,
    workspace,
    A_log,
    dt_bias,
    lower_bound,
    initial_state=None,
    final_state=None,
    cu_seqlens=None,
):
    output, state = chunk_kda_with_fused_gate(
        q,
        k,
        v.clone(),
        g,
        beta.float().sigmoid(),
        A_log,
        dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=final_state is not None,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )
    out.copy_(output)
    if final_state is not None:
        final_state.copy_(state)


@cache
def register():
    library = torch.library.Library("_flashkda_C", "FRAGMENT")
    library.define("get_workspace_size(int T_total, int H, int N=1) -> int")
    library.impl(
        "get_workspace_size", lambda tokens, heads, sequences=1: 0, "CompositeExplicitAutograd"
    )
    library.define(
        "fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, "
        "Tensor(a!) out, Tensor(c!) workspace, Tensor A_log, Tensor dt_bias, float lower_bound, "
        "Tensor? initial_state=None, Tensor(b!)? final_state=None, Tensor? cu_seqlens=None) -> ()"
    )
    library.impl("fwd", _fwd, "PrivateUse1")
    return library
