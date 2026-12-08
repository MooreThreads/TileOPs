"""MUSA body for the selective-scan chunk kernel."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import LOG2E, VECTOR_ACCESS_BYTES
from tileops._kernels.mamba.selective_scan import _gate, _step

__all__ = ["musa_selective_scan_chunk_kernel"]


@functools.lru_cache(maxsize=64)
def musa_selective_scan_chunk_kernel(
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
    itemsize = torch.empty((), dtype=getattr(torch, dtype)).element_size()

    @tilelang.jit(out_idx=[], compile_flags=["--use_fast_math"])
    def _func(warps: int, items: int):
        batch = T.dynamic("batch")
        chunk = 32 * items
        # State n's rate and carried state live in lane n % 32's slot n // 32.
        slots = (dstate + 31) // 32
        if group_dim % warps:
            raise ValueError(f"{warps} warps do not divide a group's {group_dim} channels")
        # Every row of u / delta / z / y and every lane's items are whole 16-byte vectors.
        vectors = (seqlen * itemsize) % VECTOR_ACCESS_BYTES == 0 and (
            items * itemsize
        ) % VECTOR_ACCESS_BYTES == 0

        @T.macro
        def scan_states(
            Bs,
            Cs,
            rate,
            carry,
            dt,
            du,
            av,
            bv,
            yv,
            bn,
            cn,
            lane,
            span,
            cuts,
            masked: bool,
            serial: bool,
        ):
            """Every state of one run: each lane scans its segment from zero, a shuffle scan joins
            the segments, and each lane rescans from its left neighbour's end.

            *masked* restarts the state at the steps whose bit of *cuts* is set. A restart, and
            every combination across it, selects the state after it instead of scaling the one
            before it by a zero decay: that state may have overflowed, and zero times infinity
            is NaN. *serial* walks the lanes in order instead, each rescanning from the state
            the lane before it ends on: where ``dt * A > 0`` the decay product overflows float32
            before the state it scales does, so only the step-by-step recurrence keeps the
            state's float32 range.
            """
            hl = T.alloc_var("float32")
            pl = T.alloc_var("float32")
            hu = T.alloc_var("float32")
            pu = T.alloc_var("float32")
            h = T.alloc_var("float32")
            for q in T.unroll(slots):
                for nl in T.serial(T.min(32, dstate - q * 32)):
                    n = q * 32 + nl
                    r_n = T.shfl_sync(rate[q], nl)
                    c_n = T.shfl_sync(carry[q], nl)
                    for k in T.vectorized(items):
                        bn[k] = Bs[n, lane * items + k]
                    for k in T.vectorized(items):
                        cn[k] = Cs[n, lane * items + k]
                    # The lane's segment from zero: its state, and its decay as one
                    # exponential of the summed steps; zero where a sequence starts in it.
                    hl = T.float32(0)
                    for k in T.unroll(items):
                        av[k] = T.exp2(dt[k] * r_n)
                        bv[k] = du[k] * T.cast(bn[k], "float32")
                        if not serial:
                            if masked:
                                hl = T.if_then_else((cuts >> k) & 1 == 1, bv[k], av[k] * hl + bv[k])
                            else:
                                hl = av[k] * hl + bv[k]
                    if serial:
                        h = c_n
                        for j in T.serial(32):
                            if lane == j:
                                for k in T.unroll(items):
                                    if masked:
                                        h = T.if_then_else(
                                            (cuts >> k) & 1 == 1, bv[k], av[k] * h + bv[k]
                                        )
                                    else:
                                        h = av[k] * h + bv[k]
                                    yv[k] = yv[k] + T.cast(cn[k], "float32") * h
                            h = T.shfl_sync(h, j)
                        ends = h
                    else:
                        if masked:
                            pl = T.if_then_else(cuts == 0, T.exp2(span * r_n), T.float32(0))
                        else:
                            pl = T.exp2(span * r_n)
                        # Inclusive scan of (decay, state) over the lanes. With dt * A <= 0
                        # every decay product is at most one.
                        for s in T.unroll(5):
                            hu = T.shfl_up(hl, 1 << s)
                            pu = T.shfl_up(pl, 1 << s)
                            if lane >= (1 << s):
                                if masked:
                                    hl = T.if_then_else(pl == 0, hl, pl * hu + hl)
                                else:
                                    hl = pl * hu + hl
                                pl = pl * pu
                        # Each lane restarts from the state its left neighbour ends on.
                        hu = T.shfl_up(hl, 1)
                        pu = T.shfl_up(pl, 1)
                        if masked:
                            h = T.if_then_else(
                                lane > 0, T.if_then_else(pu == 0, hu, pu * c_n + hu), c_n
                            )
                        else:
                            h = T.if_then_else(lane > 0, pu * c_n + hu, c_n)
                        for k in T.unroll(items):
                            if masked:
                                h = T.if_then_else((cuts >> k) & 1 == 1, bv[k], av[k] * h + bv[k])
                            else:
                                h = av[k] * h + bv[k]
                            yv[k] = yv[k] + T.cast(cn[k], "float32") * h
                        hs = T.shfl_sync(hl, 31)
                        ps = T.shfl_sync(pl, 31)
                        if masked:
                            ends = hs + T.if_then_else(ps == 0, T.float32(0), ps * c_n)
                        else:
                            ends = hs + ps * c_n
                    if lane == nl:
                        carry[q] = ends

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
            # A warp is one channel; lane l holds items [l * items, (l + 1) * items) of each
            # chunk-long run of the sequence. The CTA's channels share one group, so B and C
            # of the run are staged once for all its warps.
            with T.Kernel(dim // warps, batch, threads=32 * warps) as (bc, b):
                # Two CTAs an SM: caps a thread at 128 registers.
                T.annotate_min_blocks_per_sm(2)
                tx = T.get_thread_binding()
                lane = tx % 32
                c = bc * warps + tx // 32
                g = (bc * warps) // group_dim
                Bs = T.alloc_shared((dstate, chunk), dtype)
                Cs = T.alloc_shared((dstate, chunk), dtype)
                rate = T.alloc_local((slots,), "float32")
                carry = T.alloc_local((slots,), "float32")
                dt = T.alloc_local((items,), "float32")
                du = T.alloc_local((items,), "float32")
                uf = T.alloc_local((items,), "float32")
                av = T.alloc_local((items,), "float32")
                bv = T.alloc_local((items,), "float32")
                yv = T.alloc_local((items,), "float32")
                raw_u = T.alloc_local((items,), dtype)
                raw_d = T.alloc_local((items,), dtype)
                raw_z = T.alloc_local((items,), dtype)
                ids = T.alloc_local((items,), "int32")
                out = T.alloc_local((items,), dtype)
                bn = T.alloc_local((items,), dtype)
                cn = T.alloc_local((items,), dtype)
                span = T.alloc_var("float32")
                # Bit k: step k of the lane's segment starts a sequence.
                cuts = T.alloc_var("int32")
                # A step grows the state where dt * A > 0: whether the channel has a rising and
                # a falling rate, and whether a run has a rising and a falling step.
                rises = T.alloc_var("int32")
                falls = T.alloc_var("int32")
                up = T.alloc_var("int32")
                down = T.alloc_var("int32")
                grows = T.alloc_var("int32")
                rises = 0
                falls = 0
                for q in T.unroll(slots):
                    nq = T.min(q * 32 + lane, dstate - 1)
                    rate[q] = A[c, nq] * T.float32(LOG2E)
                    carry[q] = initial_states[b, c, nq] if has_init else T.float32(0)
                    rises = rises | T.any_sync(rate[q] > 0)
                    falls = falls | T.any_sync(rate[q] < 0)

                for ci in T.serial(T.ceildiv(seqlen, chunk)):
                    t0 = ci * chunk
                    base = t0 + lane * items
                    full = t0 + chunk <= seqlen
                    T.sync_threads()
                    for n, t in T.Parallel(dstate, chunk):
                        Bs[n, t] = T.if_then_else(
                            t0 + t < seqlen,
                            B_in[b, g, n, T.min(t0 + t, seqlen - 1)],
                            T.cast(0, dtype),
                        )
                    for n, t in T.Parallel(dstate, chunk):
                        Cs[n, t] = T.if_then_else(
                            t0 + t < seqlen,
                            C_in[b, g, n, T.min(t0 + t, seqlen - 1)],
                            T.cast(0, dtype),
                        )
                    T.sync_threads()
                    if full and vectors:
                        for k in T.vectorized(items):
                            raw_u[k] = u[b, c, base + k]
                        for k in T.vectorized(items):
                            raw_d[k] = delta[b, c, base + k]
                    else:
                        for k in T.unroll(items):
                            raw_u[k] = u[b, c, T.min(base + k, seqlen - 1)]
                            raw_d[k] = delta[b, c, T.min(base + k, seqlen - 1)]
                    if has_seq_idx:
                        if full and vectors:
                            for k in T.vectorized(items):
                                ids[k] = seq_idx[b, base + k]
                        else:
                            for k in T.unroll(items):
                                ids[k] = seq_idx[b, T.min(base + k, seqlen - 1)]
                    span = T.float32(0)
                    cuts = 0
                    up = 0
                    down = 0
                    for k in T.unroll(items):
                        t = base + k
                        # A step past the sequence decays by one and adds nothing.
                        live = t < seqlen
                        x = T.cast(raw_d[k], "float32") + (
                            delta_bias[c] if has_bias else T.float32(0)
                        )
                        dt[k] = T.if_then_else(live, _step(x, softplus), T.float32(0))
                        uf[k] = T.if_then_else(live, T.cast(raw_u[k], "float32"), T.float32(0))
                        du[k] = dt[k] * uf[k]
                        yv[k] = T.float32(0)
                        span = span + dt[k]
                        up = up | T.cast(dt[k] > 0, "int32")
                        down = down | T.cast(dt[k] < 0, "int32")
                        if has_seq_idx:
                            before = T.if_then_else(
                                k > 0, ids[T.max(k - 1, 0)], seq_idx[b, T.max(base - 1, 0)]
                            )
                            starts = T.And(T.And(t > 0, live), ids[k] != before)
                            cuts = cuts | (T.cast(starts, "int32") << k)
                    # Only a run with a growing step walks its lanes in order, and only a run
                    # with a sequence start pays for the restarts. The softplus is never negative.
                    if softplus:
                        grows = rises
                    else:
                        grows = T.any_sync(
                            T.Or(T.And(up != 0, rises != 0), T.And(down != 0, falls != 0))
                        )
                    run = (Bs, Cs, rate, carry, dt, du, av, bv, yv, bn, cn, lane, span, cuts)
                    if grows != 0:
                        scan_states(*run, has_seq_idx, True)
                    elif has_seq_idx and T.any_sync(cuts != 0) != 0:
                        scan_states(*run, True, False)
                    else:
                        scan_states(*run, False, False)
                    if has_gate:
                        if full and vectors:
                            for k in T.vectorized(items):
                                raw_z[k] = z[b, c, base + k]
                        else:
                            for k in T.unroll(items):
                                raw_z[k] = z[b, c, T.min(base + k, seqlen - 1)]
                    for k in T.unroll(items):
                        acc = yv[k] + uf[k] * D_in[c] if has_skip else yv[k]
                        if has_gate:
                            acc = _gate(acc, T.cast(raw_z[k], "float32"))
                        out[k] = T.cast(acc, dtype)
                    if full and vectors:
                        for k in T.vectorized(items):
                            y[b, c, base + k] = out[k]
                    else:
                        for k in T.unroll(items):
                            if base + k < seqlen:
                                y[b, c, base + k] = out[k]
                for q in T.unroll(slots):
                    if q * 32 + lane < dstate:
                        final_states[b, c, q * 32 + lane] = carry[q]

        return main

    return _func
