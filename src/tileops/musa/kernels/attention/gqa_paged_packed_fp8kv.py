import functools

import tilelang
import tilelang.language as T
import torch

from tileops.musa.kernels.attention.gqa_paged_packed import prefix
from tileops.musa.kernels.attention.gqa_paged_packed_factory import musa_dense_prefill_kernel


@functools.lru_cache(maxsize=32)
def gather(
    batch,
    width,
    page_size,
    heads,
    dim,
    dtype,
    rotary_dim,
    positions,
    layout,
    cache_dtype,
    request_scales,
):
    capacity = width * page_size
    pool = T.dynamic("pool")
    half = max(rotary_dim // 2, 1)

    @T.prim_func
    def main(
        k: T.Tensor((pool, heads, dim), cache_dtype),
        v: T.Tensor((pool, heads, dim), cache_dtype),
        lengths: T.Tensor((batch,), "int32"),
        table: T.Tensor((batch, width), "int32"),
        offsets: T.Tensor((batch + 1,), "int32"),
        cos: T.Tensor((positions, half), dtype),
        sin: T.Tensor((positions, half), dtype),
        packed_k: T.Tensor((batch * capacity, heads, dim), dtype),
        packed_v: T.Tensor((batch * capacity, heads, dim), dtype),
        k_scale: T.Tensor((batch * heads if request_scales else 1,), "float32"),
        v_scale: T.Tensor((batch * heads if request_scales else 1,), "float32"),
    ):
        with T.Kernel(batch, T.ceildiv(capacity * heads * dim, 256), threads=128) as (
            request,
            block,
        ):
            for index in T.Parallel(256):
                linear = block * 256 + index
                position = linear // (heads * dim)
                head = linear // dim % heads
                channel = linear % dim
                if position < lengths[request]:
                    physical = (
                        table[request, position // page_size] * page_size + position % page_size
                    )
                    scale_index = request * heads + head if request_scales else 0
                    key_scale = k_scale[scale_index]
                    value_scale = v_scale[scale_index]
                    value = T.alloc_var(
                        "float32", T.cast(k[physical, head, channel], "float32") * key_scale
                    )
                    if rotary_dim > 0 and channel < rotary_dim:
                        if layout == "neox":
                            frequency = channel % half
                            first = channel < half
                            partner = T.if_then_else(first, channel + half, channel - half)
                        else:
                            frequency = channel // 2
                            first = channel % 2 == 0
                            partner = T.if_then_else(first, channel + 1, channel - 1)
                        other = T.cast(k[physical, head, partner], "float32") * key_scale
                        sine = T.cast(sin[position, frequency], "float32")
                        value = value * T.cast(
                            cos[position, frequency], "float32"
                        ) + T.if_then_else(first, -other * sine, other * sine)
                    packed_k[offsets[request] + position, head, channel] = T.cast(value, dtype)
                    packed_v[offsets[request] + position, head, channel] = T.cast(
                        T.cast(v[physical, head, channel], "float32") * value_scale, dtype
                    )

    return tilelang.compile(main, out_idx=[])


def forward(
    call,
    q,
    k,
    v,
    lengths,
    table,
    cu,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    rope_cos=None,
    rope_sin=None,
    sinks=None,
):
    batch, width = table.shape
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != v.dtype:
        raise ValueError("requires floating half queries and equal KV dtypes")
    cache_types = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float8_e4m3fn: "float8_e4m3fn",
        torch.float8_e5m2: "float8_e5m2",
    }
    if k.dtype not in cache_types or q_scale is not None:
        raise ValueError("FP8 queries are not supported by this candidate")
    if k_scale is None:
        k_scale = torch.ones((1,), device=q.device, dtype=torch.float32)
    if v_scale is None:
        v_scale = torch.ones((1,), device=q.device, dtype=torch.float32)
    if (
        k_scale.dtype != torch.float32
        or v_scale.dtype != torch.float32
        or k_scale.device != q.device
        or v_scale.device != q.device
        or k_scale.numel() != v_scale.numel()
    ):
        raise ValueError("requires matching FP32 scale tensors on the query device")
    request_scales = k_scale.numel() != 1
    if request_scales and k_scale.numel() != batch * call.heads_kv:
        raise ValueError("invalid per-request/head scale shape")
    k_scale = k_scale.contiguous().view(-1)
    v_scale = v_scale.contiguous().view(-1)
    if lengths.dtype != torch.int32 or table.dtype != torch.int32 or cu.dtype != torch.int32:
        raise ValueError("only int32 metadata supported")
    capacity = width * call.page_size
    if batch * capacity >= 2**31:
        raise ValueError("packed offsets exceed int32")
    dtype = "float16" if q.dtype == torch.float16 else "bfloat16"
    offsets = torch.empty((batch + 1,), dtype=torch.int32, device=q.device)
    packed_k = torch.empty(
        (batch * capacity, call.heads_kv, call.dim), dtype=q.dtype, device=q.device
    )
    packed_v = torch.empty_like(packed_k)
    rotary_dim = call.rotary_dim if call.fuse_rope else 0
    positions = call.max_position if call.fuse_rope else 1
    if rope_cos is None:
        rope_cos = torch.empty((1, 1), dtype=q.dtype, device=q.device)
        rope_sin = torch.empty_like(rope_cos)
    if sinks is None:
        sinks = torch.empty((call.heads,), dtype=torch.float32, device=q.device)
    prefix(batch)(lengths, offsets)
    gather(
        batch,
        width,
        call.page_size,
        call.heads_kv,
        call.dim,
        dtype,
        rotary_dim,
        positions,
        call.rope_layout,
        cache_types[k.dtype],
        request_scales,
    )(k, v, lengths, table, offsets, rope_cos, rope_sin, packed_k, packed_v, k_scale, v_scale)
    attention = musa_dense_prefill_kernel(
        batch,
        call.heads,
        call.heads_kv,
        call.dim,
        call.is_causal,
        call.sm_scale,
        call.softcap or 0.0,
        dtype,
        call.window_size_left,
        call.window_size_right,
        fuse_rope=call.fuse_rope,
        max_position=positions,
        rotary_dim=rotary_dim,
        rope_layout=call.rope_layout,
        has_sinks=call.has_sinks,
        dense_seqlen_q=q.shape[0],
        dense_seqlen_kv=capacity,
    )(32, 64, 1, 128)
    if call.fuse_rope:
        return attention(q, packed_k, packed_v, cu, offsets, rope_cos, rope_sin, sinks)
    return attention(q, packed_k, packed_v, cu, offsets, sinks)
