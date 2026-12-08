"""Use the installed FA3 wrapper's native MUSA backward for dense MLA."""

from importlib import import_module


def native_backward(provider, forward_name):
    """Resolve the native entry only for the matching MUSA FA3 wrapper ABI."""
    if provider is None or hasattr(provider, "_flash_attn_backward"):
        return None
    try:
        interface = import_module("flash_attn_3.interface")
        if getattr(provider, forward_name) is getattr(interface, forward_name):
            return interface.flashattn_varlen_bwd_interface
    except (ImportError, AttributeError):
        return None
    return None


def adapt_fa3_backward(provider, original, workload):
    """Bind the wrapper's autograd backward entry without re-running its forward."""
    backward = native_backward(provider, "flash_attn_func")
    if backward is None:
        return original

    def run(do, q, k, v, o, lse):
        return backward(
            q,
            k,
            v,
            o,
            do,
            lse,
            q.size(1),
            k.size(1),
            is_causal=workload.is_causal,
            smscale=workload.sm_scale,
        )

    return run
