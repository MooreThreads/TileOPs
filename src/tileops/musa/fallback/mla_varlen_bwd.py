"""Use the installed FA3 wrapper's native MUSA backward for packed MLA."""

from tileops.musa.fallback.mla_dense_bwd import native_backward


def adapt_fa3_backward(provider, original, workload):
    """Bind the native backward to the packed inputs without running forward."""
    backward = native_backward(provider, "flash_attn_varlen_func")
    if backward is None:
        return original
    max_q, max_kv = max(workload.q_lens), max(workload.kv_lens)

    def run(do, q, k, v, o, lse, cu_q, cu_kv):
        return backward(
            q,
            k,
            v,
            o,
            do,
            lse,
            max_q,
            max_kv,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_kv,
            is_causal=workload.is_causal,
            smscale=workload.sm_scale,
        )

    return run
