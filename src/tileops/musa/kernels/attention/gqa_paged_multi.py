"""MUSA packed multi-token paged GQA with bounded score slabs."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.gqa.paged import GQAPagedFwdKernel
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.attention.gqa_paged import MusaGQAPagedDecodeKernel
from tileops.musa.kernels.attention.gqa_paged_fp8_tme import fp8_forward, fp8_plan
from tileops.musa.kernels.attention.gqa_paged_long_tme import (
    can_use_long_tme,
    can_use_m256_tme,
    long_forward,
)
from tileops.musa.kernels.attention.gqa_paged_window_tme import can_use_window_tme, window_forward


@functools.lru_cache(maxsize=64)
def _scores(
    heads,
    heads_kv,
    dim,
    page_size,
    query_dtype,
    cache_dtype,
    causal,
    scale,
    softcap,
    left,
    right,
    q_fp8,
    kv_fp8,
    request_scales,
    rotary_dim,
    max_position,
    rope_layout,
    dtype,
):
    half = rotary_dim // 2

    @tilelang.jit(out_idx=[])
    def build():
        total = T.dynamic("total")
        batch = T.dynamic("batch")
        pool_rows = T.dynamic("pool_rows")
        width = T.dynamic("width")

        @T.prim_func
        def main(
            q: T.Tensor((total, heads, dim), query_dtype),
            k: T.Tensor((pool_rows, heads_kv, dim), cache_dtype),
            lengths: T.Tensor((batch,), "int32"),
            table: T.Tensor((batch, width), "int32"),
            cu: T.Tensor((batch + 1,), "int32"),
            q_scale: T.Tensor((batch * heads_kv,), "float32"),
            k_scale: T.Tensor((batch * heads_kv if request_scales else 1,), "float32"),
            cos: T.Tensor((max_position, max(half, 1)), dtype),
            sin: T.Tensor((max_position, max(half, 1)), dtype),
            scores: T.Tensor((16, heads, width * page_size), "float32"),
            offset: T.int32,
        ):
            with T.Kernel(16, heads, T.ceildiv(width * page_size, 128), threads=128) as (
                row,
                head,
                tile,
            ):
                query = offset + row
                for index in T.Parallel(128):
                    position = tile * 128 + index
                    if (query < total) & (position < width * page_size):
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (query >= cu[candidate]) & (query < cu[candidate + 1]):
                                request = candidate
                        query_pos = (
                            lengths[request] - (cu[request + 1] - cu[request]) + query - cu[request]
                        )
                        valid = T.alloc_var("bool", position < lengths[request])
                        if causal:
                            valid = valid & (position <= query_pos)
                        if left >= 0:
                            valid = valid & (position >= query_pos - left)
                        if right >= 0:
                            valid = valid & (position <= query_pos + right)
                        dot = T.alloc_var("float32", 0)
                        if valid:
                            physical = (
                                table[request, position // page_size] * page_size
                                + position % page_size
                            )
                            for channel in T.serial(dim):
                                kv_head = head // (heads // heads_kv)
                                qvalue = T.alloc_var(
                                    "float32", T.cast(q[query, head, channel], "float32")
                                )
                                kvalue = T.alloc_var(
                                    "float32", T.cast(k[physical, kv_head, channel], "float32")
                                )
                                if q_fp8:
                                    qvalue *= q_scale[request * heads_kv + kv_head]
                                if kv_fp8:
                                    kvalue *= k_scale[
                                        request * heads_kv + kv_head if request_scales else 0
                                    ]
                                if rotary_dim > 0 and channel < rotary_dim:
                                    if rope_layout == "neox":
                                        frequency = channel % half
                                        first = channel < half
                                        partner = T.if_then_else(
                                            first, channel + half, channel - half
                                        )
                                    else:
                                        frequency = channel // 2
                                        first = channel % 2 == 0
                                        partner = T.if_then_else(first, channel + 1, channel - 1)
                                    qother = T.alloc_var(
                                        "float32", T.cast(q[query, head, partner], "float32")
                                    )
                                    kother = T.alloc_var(
                                        "float32", T.cast(k[physical, kv_head, partner], "float32")
                                    )
                                    if q_fp8:
                                        qother *= q_scale[request * heads_kv + kv_head]
                                    if kv_fp8:
                                        kother *= k_scale[
                                            request * heads_kv + kv_head if request_scales else 0
                                        ]
                                    qsin = T.cast(sin[query_pos, frequency], "float32")
                                    ksin = T.cast(sin[position, frequency], "float32")
                                    qvalue = qvalue * T.cast(
                                        cos[query_pos, frequency], "float32"
                                    ) + T.if_then_else(first, -qother * qsin, qother * qsin)
                                    kvalue = kvalue * T.cast(
                                        cos[position, frequency], "float32"
                                    ) + T.if_then_else(first, -kother * ksin, kother * ksin)
                                dot += qvalue * kvalue
                        score = T.alloc_var("float32", dot * T.float32(scale))
                        if softcap > 0:
                            score = T.float32(softcap) * T.tanh(score / T.float32(softcap))
                        scores[row, head, position] = T.if_then_else(
                            valid, score, -T.infinity("float32")
                        )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _reduce(heads, heads_kv, dim, page_size, dtype, cache_dtype, kv_fp8, request_scales, has_sinks):
    @tilelang.jit(out_idx=[])
    def build():
        total = T.dynamic("total")
        batch = T.dynamic("batch")
        pool_rows = T.dynamic("pool_rows")
        width = T.dynamic("width")

        @T.prim_func
        def main(
            scores: T.Tensor((16, heads, width * page_size), "float32"),
            v: T.Tensor((pool_rows, heads_kv, dim), cache_dtype),
            lengths: T.Tensor((batch,), "int32"),
            table: T.Tensor((batch, width), "int32"),
            cu: T.Tensor((batch + 1,), "int32"),
            v_scale: T.Tensor((batch * heads_kv if request_scales else 1,), "float32"),
            sinks: T.Tensor((heads,), "float32"),
            output: T.Tensor((total, heads, dim), dtype),
            offset: T.int32,
        ):
            with T.Kernel(16, heads, T.ceildiv(dim, 128), threads=128) as (row, head, tile):
                query = offset + row
                for index in T.Parallel(128):
                    channel = tile * 128 + index
                    if (query < total) & (channel < dim):
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (query >= cu[candidate]) & (query < cu[candidate + 1]):
                                request = candidate
                        maximum = T.alloc_var(
                            "float32", sinks[head] if has_sinks else -T.infinity("float32")
                        )
                        total_weight = T.alloc_var("float32", 1 if has_sinks else 0)
                        value = T.alloc_var("float32", 0)
                        for position in T.serial(lengths[request]):
                            score = scores[row, head, position]
                            if score != -T.infinity("float32"):
                                new_max = T.max(maximum, score)
                                factor = T.exp(maximum - new_max)
                                weight = T.exp(score - new_max)
                                physical = (
                                    table[request, position // page_size] * page_size
                                    + position % page_size
                                )
                                kv_head = head // (heads // heads_kv)
                                vvalue = T.alloc_var(
                                    "float32", T.cast(v[physical, kv_head, channel], "float32")
                                )
                                if kv_fp8:
                                    vvalue *= v_scale[
                                        request * heads_kv + kv_head if request_scales else 0
                                    ]
                                value = value * factor + weight * vvalue
                                total_weight = total_weight * factor + weight
                                maximum = new_max
                        output[query, head, channel] = T.cast(
                            T.if_then_else(total_weight > 0, value / total_weight, T.float32(0)),
                            dtype,
                        )

        return main

    return build()


class MusaGQAPagedMultiKernel(GQAPagedFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    @classmethod
    def refusal(cls, call):
        if MusaGQAPagedDecodeKernel.refusal(call) is None:
            return "the dedicated paged decode kernel serves this call"
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16 output"
        if call.query_dtype not in (call.dtype, torch.float8_e4m3fn) or call.cache_dtype not in (
            call.dtype,
            torch.float8_e4m3fn,
        ):
            return "requires 16-bit or FP8 query and cache"
        if call.return_lse:
            return "LSE is not implemented"
        if call.heads_kv <= 0 or call.heads % call.heads_kv or call.page_size <= 0:
            return "requires divisible heads and a positive page size"
        return super().refusal(call)

    def __init__(self, call):
        Kernel.__init__(self, device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.init_config()
        self.config = {"threads": 256 if call.dim > 128 else 128}
        dtype = self.dtype_to_str(call.dtype)
        scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
        self.scores_kernel = _scores(
            call.heads,
            call.heads_kv,
            call.dim,
            call.page_size,
            self.dtype_to_str(call.query_dtype),
            self.dtype_to_str(call.cache_dtype),
            call.is_causal,
            scale,
            call.softcap or 0.0,
            call.window_size_left,
            call.window_size_right,
            call.query_dtype == torch.float8_e4m3fn,
            call.cache_dtype == torch.float8_e4m3fn,
            call.per_request_kv_scale,
            call.rotary_dim if call.fuse_rope else 0,
            call.max_position if call.fuse_rope else 1,
            call.rope_layout,
            dtype,
        )
        self.reduce_kernel = _reduce(
            call.heads,
            call.heads_kv,
            call.dim,
            call.page_size,
            dtype,
            self.dtype_to_str(call.cache_dtype),
            call.cache_dtype == torch.float8_e4m3fn,
            call.per_request_kv_scale,
            call.has_sinks,
        )

    @property
    def default_config(self):
        return {}

    def forward(
        self,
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
        if can_use_window_tme(self.call, q, k, v, lengths, table, cu):
            return window_forward(self.call, q, k, v, lengths, table, cu)
        if self.call.is_fp8 and rope_cos is None and rope_sin is None and sinks is None:
            scales = (q_scale, k_scale, v_scale)
            block_m = fp8_plan(self.call, q, k, v, lengths, table, cu, scales)
            if block_m:
                return fp8_forward(self.call, q, k, v, lengths, table, cu, scales, block_m)
        if q.dtype == torch.bfloat16 and can_use_long_tme(self.call, q, k, v, lengths, table, cu):
            return long_forward(self.call, q, k, v, lengths, table, cu)
        if can_use_m256_tme(self.call, q, k, v, lengths, table, cu):
            return long_forward(self.call, q, k, v, lengths, table, cu, m256=True)
        # Gather the pages once and run the packed flash prefill: the slab path below costs
        # two launches per sixteen query rows and a score slab per slab of queries.
        try:
            from tileops.musa.kernels.attention.gqa_paged_prefill import forward as prefill_forward

            if q.numel():
                return prefill_forward(
                    self.call,
                    q,
                    k,
                    v,
                    lengths,
                    table,
                    cu,
                    q_scale,
                    k_scale,
                    v_scale,
                    rope_cos,
                    rope_sin,
                    sinks,
                )
        except ValueError:
            pass
        if (
            q.shape[0] >= 8192
            and table.shape[1] * self.call.page_size >= 32768
            and self.call.is_causal
            and not self.call.fuse_rope
            and not self.call.has_sinks
            and not self.call.softcap
            and self.call.window_size_left < 0
            and self.call.window_size_right < 0
            and q.dtype == torch.float16
            and q.dtype == self.call.dtype
            and k.dtype == v.dtype == torch.float8_e4m3fn
            and q_scale is None
            and k_scale is not None
            and v_scale is not None
            and k_scale.dtype == v_scale.dtype == torch.float32
            and k_scale.device == v_scale.device == q.device
            and k_scale.numel() == v_scale.numel() == 1
            and lengths.dtype == table.dtype == cu.dtype == torch.int32
            and all(
                tensor.is_contiguous() for tensor in (q, k, v, lengths, table, cu, k_scale, v_scale)
            )
            and lengths.shape[0] * table.shape[1] * self.call.page_size < 2**31
        ):
            from tileops.musa.kernels.attention.gqa_paged_packed_fp8kv import (
                forward as fp8kv_forward,
            )

            return fp8kv_forward(
                self.call,
                q,
                k,
                v,
                lengths,
                table,
                cu,
                q_scale,
                k_scale,
                v_scale,
                rope_cos,
                rope_sin,
                sinks,
            )
        if (
            q.shape[0] > 0
            and table.shape[1] * self.call.page_size >= 32768
            and self.call.is_causal
            and self.call.fuse_rope
            and not self.call.is_fp8
            and not self.call.has_sinks
            and not self.call.softcap
            and self.call.window_size_left < 0
            and self.call.window_size_right < 0
            and q.dtype in (torch.float16, torch.bfloat16)
            and q.dtype == k.dtype == v.dtype == self.call.dtype
            and lengths.dtype == table.dtype == cu.dtype == torch.int32
            and rope_cos is not None
            and rope_sin is not None
            and rope_cos.dtype == rope_sin.dtype == q.dtype
            and all(
                tensor.is_contiguous()
                for tensor in (q, k, v, lengths, table, cu, rope_cos, rope_sin)
            )
            and lengths.shape[0] * table.shape[1] * self.call.page_size < 2**31
        ):
            from tileops.musa.kernels.attention.gqa_paged_packed import forward as packed_forward

            return packed_forward(
                self.call,
                q,
                k,
                v,
                lengths,
                table,
                cu,
                q_scale,
                k_scale,
                v_scale,
                rope_cos,
                rope_sin,
                sinks,
            )
        scores = torch.empty(
            (16, self.call.heads, table.shape[1] * self.call.page_size),
            dtype=torch.float32,
            device=q.device,
        )
        output = torch.empty(q.shape, dtype=self.call.dtype, device=q.device)
        if q_scale is None:
            q_scale = torch.empty(
                (lengths.shape[0] * self.call.heads_kv,), dtype=torch.float32, device=q.device
            )
        if k_scale is None:
            k_scale = torch.empty((1,), dtype=torch.float32, device=q.device)
            v_scale = torch.empty_like(k_scale)
        if rope_cos is None:
            rope_cos = torch.empty((1, 1), dtype=self.call.dtype, device=q.device)
            rope_sin = torch.empty_like(rope_cos)
        if sinks is None:
            sinks = torch.empty((self.call.heads,), dtype=torch.float32, device=q.device)
        for offset in range(0, q.shape[0], 16):
            self.scores_kernel(
                q,
                k,
                lengths,
                table,
                cu,
                q_scale.reshape(-1),
                k_scale.reshape(-1),
                rope_cos,
                rope_sin,
                scores,
                offset,
            )
            self.reduce_kernel(
                scores, v, lengths, table, cu, v_scale.reshape(-1), sinks, output, offset
            )
        return output
