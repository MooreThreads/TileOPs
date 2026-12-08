"""MUSA body for the selective-scan step kernel."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E
from tileops._kernels.mamba.selective_scan import _gate, _step

__all__ = ["musa_selective_scan_step_kernel"]


@functools.lru_cache(maxsize=64)
def musa_selective_scan_step_kernel(
    dim: int,
    seqlen: int,
    dstate: int,
    groups: int,
    dtype: str,
    has_skip: bool,
    has_gate: bool,
    has_bias: bool,
    has_seq_idx: bool,
    has_init: bool,
    softplus: bool,
):
    group_dim = dim // groups

    @tilelang.jit(out_idx=[], compile_flags=["--use_fast_math"])
    def _func(threads: int, states: int):
        batch = T.dynamic("batch")
        # A channel's lanes, each holding `states` of its states; they sum y with shfl_xor.
        lanes = dstate // states
        channels = threads // lanes
        if dstate % states or 32 % lanes:
            raise ValueError(
                f"{states} states a thread do not split {dstate} over a power of two of lanes"
            )

        @T.prim_func
        def main(
            u: T.Tensor((batch, dim, seqlen), dtype),
            delta: T.Tensor((batch, dim, seqlen), dtype),
            A: T.Tensor((dim, dstate), "float32"),
            B_in: T.Tensor((batch, groups, dstate, seqlen), dtype),
            C_in: T.Tensor((batch, groups, dstate, seqlen), dtype),
            D_in: T.Tensor((dim,), "float32"),
            z: T.Tensor((batch, dim, seqlen), dtype),
            delta_bias: T.Tensor((dim,), "float32"),
            seq_idx: T.Tensor((batch, seqlen), "int32"),
            initial_states: T.Tensor((batch, dim, dstate), "float32"),
            y: T.Tensor((batch, dim, seqlen), dtype),
            final_states: T.Tensor((batch, dim, dstate), "float32"),
        ):
            with T.Kernel(T.ceildiv(dim, channels), batch, threads=threads) as (bc, b):
                tx = T.get_thread_binding()
                c = bc * channels + tx // lanes
                n0 = (tx % lanes) * states
                rate = T.alloc_local((states,), "float32")
                h = T.alloc_local((states,), "float32")
                bv = T.alloc_local((states,), dtype)
                cv = T.alloc_local((states,), dtype)
                acc = T.alloc_var("float32")
                dt = T.alloc_var("float32")
                skip = T.alloc_var("float32")
                if c < dim:
                    g = c // group_dim
                    # Read before the arithmetic, so its load is not one more round trip after it.
                    skip = D_in[c] if has_skip else T.float32(0)
                    for n in T.unroll(states):
                        rate[n] = A[c, n0 + n]
                    if has_init:
                        for n in T.unroll(states):
                            h[n] = initial_states[b, c, n0 + n]
                    else:
                        for n in T.unroll(states):
                            h[n] = T.float32(0)
                    for t in T.serial(seqlen):
                        for n in T.unroll(states):
                            bv[n] = B_in[b, g, n0 + n, t]
                            cv[n] = C_in[b, g, n0 + n, t]
                        x = T.cast(delta[b, c, t], "float32") + (
                            delta_bias[c] if has_bias else T.float32(0)
                        )
                        # A variable, so the softplus is computed once, not at each use.
                        dt = _step(x, softplus)
                        uf = T.cast(u[b, c, t], "float32")
                        du = dt * uf
                        if has_seq_idx and T.And(
                            t > 0, seq_idx[b, t] != seq_idx[b, T.max(t - 1, 0)]
                        ):
                            for n in T.unroll(states):
                                h[n] = T.float32(0)
                        acc = T.float32(0)
                        for n in T.unroll(states):
                            h[n] = T.exp2(dt * rate[n] * T.float32(LOG2E)) * h[n] + du * T.cast(
                                bv[n], "float32"
                            )
                            acc = acc + T.cast(cv[n], "float32") * h[n]
                        for s in T.unroll(5):
                            if (1 << s) < lanes:
                                acc = acc + T.shfl_xor(acc, 1 << s)
                        if has_skip:
                            acc = acc + uf * skip
                        if has_gate:
                            acc = _gate(acc, T.cast(z[b, c, t], "float32"))
                        if tx % lanes == 0:
                            y[b, c, t] = T.cast(acc, dtype)
                    for n in T.unroll(states):
                        final_states[b, c, n0 + n] = h[n]

        return main

    return _func
