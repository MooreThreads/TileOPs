"""Affine prefix scan from vLLM MUSA csrc/mamba/selective_scan_fwd.cu."""

import triton
import triton.language as tl
from triton.language.extra.musa import libdevice


@triton.jit
def _compose(alpha_left, beta_left, alpha_right, beta_right):
    return alpha_right * alpha_left, alpha_right * beta_left + beta_right


@triton.jit
def _scan(
    u,
    states,
    delta,
    a,
    b,
    c,
    d,
    z,
    bias,
    starts,
    indices,
    flags,
    sequence: tl.constexpr,
    dim_per_group: tl.constexpr,
    dstate: tl.constexpr,
    us: tl.constexpr,
    ts: tl.constexpr,
    bs: tl.constexpr,
    cs: tl.constexpr,
    zs: tl.constexpr,
    ss: tl.constexpr,
    aa: tl.constexpr,
    sp: tl.constexpr,
    bt: tl.constexpr,
    bd: tl.constexpr,
):
    request = tl.program_id(0).to(tl.int64)
    dim = tl.program_id(1).to(tl.int64)
    group = dim // dim_per_group
    if starts is None:
        begin, length = 0, sequence
    else:
        begin = tl.load(starts + request).to(tl.int64)
        length = tl.load(starts + request + 1).to(tl.int64) - begin

    state_slot = tl.load(indices + request).to(tl.int64)
    state_idx = tl.arange(0, bd)
    lane = tl.arange(0, bt)
    state_ptr = states + state_slot * ss[0] + dim * ss[1] + state_idx * ss[2]
    carry = tl.full((bd,), 0.0, tl.float32)
    if tl.load(flags + request):
        carry = tl.load(state_ptr, state_idx < dstate, 0).to(tl.float32)

    av = tl.load(a + dim * aa[0] + state_idx * aa[1], state_idx < dstate, 0)
    qb = tl.load(bias + dim) if bias is not None else 0.0
    dv = tl.load(d + dim) if d is not None else 0.0
    for chunk in range(tl.cdiv(length, bt)):
        time = chunk * bt + lane
        absolute = begin + time
        active = time < length
        x = tl.load(u + request * us[0] + dim * us[1] + absolute * us[2], active, 0).to(tl.float32)
        step_ptr = delta + request * ts[0] + dim * ts[1] + absolute * ts[2]
        dt = tl.load(step_ptr, active, 0).to(tl.float32) + qb
        if sp:
            dt = tl.where(dt <= 20.0, libdevice.log1p(tl.exp(dt)), dt)
        ptr_b = (
            b
            + request * bs[0]
            + group * bs[1]
            + state_idx[:, None] * bs[2]
            + absolute[None, :] * bs[3]
        )
        ptr_c = (
            c
            + request * cs[0]
            + group * cs[1]
            + state_idx[:, None] * cs[2]
            + absolute[None, :] * cs[3]
        )
        mask = (state_idx[:, None] < dstate) & active[None, :]
        bv = tl.load(ptr_b, mask, 0).to(tl.float32)
        cv = tl.load(ptr_c, mask, 0).to(tl.float32)
        alpha = tl.where(active[None, :], tl.exp(dt[None, :] * av[:, None]), 1.0)
        beta = tl.where(active[None, :], bv * (dt * x)[None, :], 0.0)
        prefix_a, prefix_b = tl.associative_scan((alpha, beta), 1, _compose)
        values = prefix_a * carry[:, None] + prefix_b
        carry = tl.sum(tl.where(lane[None, :] == bt - 1, values, 0.0), 1)
        output = tl.sum(values * cv, 0) + dv * x
        if z is not None:
            z_ptr = z + request * zs[0] + dim * zs[1] + absolute * zs[2]
            gate = tl.load(z_ptr, active, 0).to(tl.float32)
            output *= gate / (1.0 + tl.exp(-gate))
            tl.store(z_ptr, output, active)
        else:
            tl.store(step_ptr, output, active)
    tl.store(state_ptr, carry, state_idx < dstate)


def selective_scan_fn(
    u,
    ssm_states,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    *,
    query_start_loc,
    cache_indices,
    has_initial_state,
):
    def strides(tensor):
        if tensor is None:
            return (0, 0, 0)
        return ((0,) if query_start_loc is not None else ()) + tensor.stride()

    batch, dim, length = u.shape if query_start_loc is None else (cache_indices.numel(), *u.shape)
    groups = B.shape[-3]
    dstate = A.shape[-1]
    _scan[(batch, dim)](
        u,
        ssm_states,
        delta,
        A,
        B,
        C,
        D,
        z,
        delta_bias,
        query_start_loc,
        cache_indices,
        has_initial_state,
        length,
        dim // groups,
        dstate,
        strides(u),
        strides(delta),
        strides(B),
        strides(C),
        strides(z),
        ssm_states.stride(),
        A.stride(),
        delta_softplus,
        128,
        triton.next_power_of_2(dstate),
    )
    return delta if z is None else z
