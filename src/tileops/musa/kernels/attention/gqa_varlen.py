"""MUSA packed GQA with bounded query-slab score storage."""

import functools
from dataclasses import replace

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import GQAVarlenFwdInterface
from tileops._kernels.attention.varlen_rope import VarlenKeyRoPE
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.attention.gqa_prefill_varlen import _gqa_prefill_varlen_fwd_kernel
from tileops.musa.kernels.attention.gqa_varlen_permute import pad_prefill_inputs, permuted_prefill
from tileops.musa.kernels.attention.gqa_varlen_rope_split import rope_split_decode, rope_split_plan


@functools.lru_cache(maxsize=32)
def _dequantize_tokens(batch, heads, heads_kv, dim, dtype):
    groups = heads // heads_kv

    @tilelang.jit(out_idx=[], target="musa")
    def build():
        total_q = T.dynamic("total_q")
        total_k = T.dynamic("total_k")

        @T.macro
        def request_at(offsets, token, request):
            for candidate in T.serial(1, batch):
                if token >= offsets[candidate]:
                    request[0] = candidate

        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, dim), "float8_e4m3fn"),
            k: T.Tensor((total_k, heads_kv, dim), "float8_e4m3fn"),
            v: T.Tensor((total_k, heads_kv, dim), "float8_e4m3fn"),
            cu_q: T.Tensor((batch + 1,), "int32"),
            cu_k: T.Tensor((batch + 1,), "int32"),
            q_scale: T.Tensor((batch, heads_kv), "float32"),
            k_scale: T.Tensor((batch, heads_kv), "float32"),
            v_scale: T.Tensor((batch, heads_kv), "float32"),
            q_out: T.Tensor((total_q, heads, dim), dtype),
            k_out: T.Tensor((total_k, heads_kv, dim), dtype),
            v_out: T.Tensor((total_k, heads_kv, dim), dtype),
        ):
            with T.Kernel(T.max(total_q, total_k), threads=128) as token:
                request = T.alloc_local((1,), "int32")
                if token < total_q:
                    request[0] = 0
                    request_at(cu_q, token, request)
                    for head, channel in T.Parallel(heads, dim):
                        q_out[token, head, channel] = (
                            T.cast(q[token, head, channel], "float32")
                            * q_scale[request[0], head // groups]
                        )
                if token < total_k:
                    request[0] = 0
                    request_at(cu_k, token, request)
                    for head, channel in T.Parallel(heads_kv, dim):
                        k_out[token, head, channel] = (
                            T.cast(k[token, head, channel], "float32") * k_scale[request[0], head]
                        )
                        v_out[token, head, channel] = (
                            T.cast(v[token, head, channel], "float32") * v_scale[request[0], head]
                        )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _dequantize(batch, heads, heads_kv, dim, dtype, rotary_dim, max_position, layout):
    half = rotary_dim // 2
    rope_width = max(half, 1)

    @tilelang.jit(out_idx=[])
    def build():
        total_q = T.dynamic("total_q")
        total_k = T.dynamic("total_k")

        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, dim), "float8_e4m3fn"),
            k: T.Tensor((total_k, heads_kv, dim), "float8_e4m3fn"),
            v: T.Tensor((total_k, heads_kv, dim), "float8_e4m3fn"),
            cu_q: T.Tensor((batch + 1,), "int32"),
            cu_k: T.Tensor((batch + 1,), "int32"),
            q_scale: T.Tensor((batch, heads_kv), "float32"),
            k_scale: T.Tensor((batch, heads_kv), "float32"),
            v_scale: T.Tensor((batch, heads_kv), "float32"),
            cos: T.Tensor((max_position, rope_width), dtype),
            sin: T.Tensor((max_position, rope_width), dtype),
            q_out: T.Tensor((total_q, heads, dim), dtype),
            k_out: T.Tensor((total_k, heads_kv, dim), dtype),
            v_out: T.Tensor((total_k, heads_kv, dim), dtype),
        ):
            with T.Kernel(
                T.ceildiv(T.max(total_q * heads, total_k * heads_kv) * dim, 128), threads=128
            ) as block:
                for lane in T.Parallel(128):
                    index = block * 128 + lane
                    if index < total_q * heads * dim:
                        token = index // (heads * dim)
                        head = index // dim % heads
                        channel = index % dim
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (token >= cu_q[candidate]) & (token < cu_q[candidate + 1]):
                                request = candidate
                        value = T.alloc_var("float32", T.cast(q[token, head, channel], "float32"))
                        if rotary_dim > 0 and channel < rotary_dim:
                            if layout == "neox":
                                frequency = channel % half
                                first = channel < half
                                partner = T.if_then_else(first, channel + half, channel - half)
                            else:
                                frequency = channel // 2
                                first = channel % 2 == 0
                                partner = T.if_then_else(first, channel + 1, channel - 1)
                            position = (
                                token
                                - cu_q[request]
                                + cu_k[request + 1]
                                - cu_k[request]
                                - (cu_q[request + 1] - cu_q[request])
                            )
                            other = T.cast(q[token, head, partner], "float32")
                            cosine = T.cast(cos[position, frequency], "float32")
                            sine = T.cast(sin[position, frequency], "float32")
                            value = value * cosine + T.if_then_else(
                                first, -other * sine, other * sine
                            )
                        q_out[token, head, channel] = T.cast(
                            value * q_scale[request, head // (heads // heads_kv)], dtype
                        )
                    if index < total_k * heads_kv * dim:
                        token = index // (heads_kv * dim)
                        head = index // dim % heads_kv
                        channel = index % dim
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (token >= cu_k[candidate]) & (token < cu_k[candidate + 1]):
                                request = candidate
                        value = T.alloc_var("float32", T.cast(k[token, head, channel], "float32"))
                        if rotary_dim > 0 and channel < rotary_dim:
                            if layout == "neox":
                                frequency = channel % half
                                first = channel < half
                                partner = T.if_then_else(first, channel + half, channel - half)
                            else:
                                frequency = channel // 2
                                first = channel % 2 == 0
                                partner = T.if_then_else(first, channel + 1, channel - 1)
                            position = token - cu_k[request]
                            other = T.cast(k[token, head, partner], "float32")
                            cosine = T.cast(cos[position, frequency], "float32")
                            sine = T.cast(sin[position, frequency], "float32")
                            value = value * cosine + T.if_then_else(
                                first, -other * sine, other * sine
                            )
                        k_out[token, head, channel] = T.cast(value * k_scale[request, head], dtype)
                        v_out[token, head, channel] = T.cast(
                            T.cast(v[token, head, channel], "float32") * v_scale[request, head],
                            dtype,
                        )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _scores(batch, heads, heads_kv, dim, dtype, causal, scale, softcap, left, right):
    @tilelang.jit(out_idx=[])
    def build():
        total_q = T.dynamic("total_q")
        total_k = T.dynamic("total_k")

        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, dim), dtype),
            k: T.Tensor((total_k, heads_kv, dim), dtype),
            cu_q: T.Tensor((batch + 1,), "int32"),
            cu_k: T.Tensor((batch + 1,), "int32"),
            scores: T.Tensor((64, heads, total_k), "float32"),
            offset: T.int32,
        ):
            with T.Kernel(64, heads, T.ceildiv(total_k, 128), threads=128) as (row, head, tile):
                query = offset + row
                for lane in T.Parallel(128):
                    key = tile * 128 + lane
                    if (query < total_q) & (key < total_k):
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (query >= cu_q[candidate]) & (query < cu_q[candidate + 1]):
                                request = candidate
                        key_pos = key - cu_k[request]
                        query_pos = (
                            query
                            - cu_q[request]
                            + cu_k[request + 1]
                            - cu_k[request]
                            - (cu_q[request + 1] - cu_q[request])
                        )
                        valid = T.alloc_var(
                            "bool", (key >= cu_k[request]) & (key < cu_k[request + 1])
                        )
                        if causal:
                            valid = valid & (key_pos <= query_pos)
                        if left >= 0:
                            valid = valid & (key_pos >= query_pos - left)
                        if right >= 0:
                            valid = valid & (key_pos <= query_pos + right)
                        dot = T.alloc_var("float32", 0)
                        if valid:
                            for channel in T.serial(dim):
                                dot += T.cast(q[query, head, channel], "float32") * T.cast(
                                    k[key, head // (heads // heads_kv), channel], "float32"
                                )
                        score = T.alloc_var("float32", dot * T.float32(scale))
                        if softcap > 0:
                            score = T.float32(softcap) * T.tanh(score / T.float32(softcap))
                        scores[row, head, key] = T.if_then_else(
                            valid, score, -T.infinity("float32")
                        )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _scores_rope(
    batch,
    heads,
    heads_kv,
    dim,
    dtype,
    causal,
    scale,
    softcap,
    left,
    right,
    max_position,
    rotary_dim,
    layout,
):
    if rotary_dim <= 0:
        return _scores(batch, heads, heads_kv, dim, dtype, causal, scale, softcap, left, right)
    half = rotary_dim // 2

    @tilelang.jit(out_idx=[])
    def build():
        total_q = T.dynamic("total_q")
        total_k = T.dynamic("total_k")

        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, dim), dtype),
            k: T.Tensor((total_k, heads_kv, dim), dtype),
            cu_q: T.Tensor((batch + 1,), "int32"),
            cu_k: T.Tensor((batch + 1,), "int32"),
            cos: T.Tensor((max_position, half), dtype),
            sin: T.Tensor((max_position, half), dtype),
            scores: T.Tensor((64, heads, total_k), "float32"),
            offset: T.int32,
        ):
            with T.Kernel(64, heads, T.ceildiv(total_k, 128), threads=128) as (row, head, tile):
                query = offset + row
                for lane in T.Parallel(128):
                    key = tile * 128 + lane
                    if (query < total_q) & (key < total_k):
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (query >= cu_q[candidate]) & (query < cu_q[candidate + 1]):
                                request = candidate
                        key_pos = key - cu_k[request]
                        query_pos = (
                            query
                            - cu_q[request]
                            + cu_k[request + 1]
                            - cu_k[request]
                            - (cu_q[request + 1] - cu_q[request])
                        )
                        valid = T.alloc_var(
                            "bool", (key >= cu_k[request]) & (key < cu_k[request + 1])
                        )
                        if causal:
                            valid = valid & (key_pos <= query_pos)
                        if left >= 0:
                            valid = valid & (key_pos >= query_pos - left)
                        if right >= 0:
                            valid = valid & (key_pos <= query_pos + right)
                        dot = T.alloc_var("float32", 0)
                        if valid:
                            for pair in T.serial(half):
                                if layout == "neox":
                                    first = pair
                                    second = pair + half
                                else:
                                    first = pair * 2
                                    second = pair * 2 + 1
                                query_first = T.cast(q[query, head, first], "float32")
                                query_second = T.cast(q[query, head, second], "float32")
                                key_first = T.cast(
                                    k[key, head // (heads // heads_kv), first], "float32"
                                )
                                key_second = T.cast(
                                    k[key, head // (heads // heads_kv), second], "float32"
                                )
                                query_cos = T.cast(cos[query_pos, pair], "float32")
                                query_sin = T.cast(sin[query_pos, pair], "float32")
                                key_cos = T.cast(cos[key_pos, pair], "float32")
                                key_sin = T.cast(sin[key_pos, pair], "float32")
                                query_rot_first = T.cast(
                                    query_first * query_cos - query_second * query_sin, dtype
                                )
                                query_rot_second = T.cast(
                                    query_second * query_cos + query_first * query_sin, dtype
                                )
                                key_rot_first = T.cast(
                                    key_first * key_cos - key_second * key_sin, dtype
                                )
                                key_rot_second = T.cast(
                                    key_second * key_cos + key_first * key_sin, dtype
                                )
                                dot += T.cast(query_rot_first, "float32") * T.cast(
                                    key_rot_first, "float32"
                                )
                                dot += T.cast(query_rot_second, "float32") * T.cast(
                                    key_rot_second, "float32"
                                )
                            for channel in T.serial(rotary_dim, dim):
                                dot += T.cast(q[query, head, channel], "float32") * T.cast(
                                    k[key, head // (heads // heads_kv), channel], "float32"
                                )
                        score = T.alloc_var("float32", dot * T.float32(scale))
                        if softcap > 0:
                            score = T.float32(softcap) * T.tanh(score / T.float32(softcap))
                        scores[row, head, key] = T.if_then_else(
                            valid, score, -T.infinity("float32")
                        )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _reduce(batch, heads, heads_kv, dim, dtype, has_sinks):
    @tilelang.jit(out_idx=[])
    def build():
        total_q = T.dynamic("total_q")
        total_k = T.dynamic("total_k")

        @T.prim_func
        def main(
            scores: T.Tensor((64, heads, total_k), "float32"),
            v: T.Tensor((total_k, heads_kv, dim), dtype),
            cu_q: T.Tensor((batch + 1,), "int32"),
            cu_k: T.Tensor((batch + 1,), "int32"),
            sinks: T.Tensor((heads,), "float32"),
            output: T.Tensor((total_q, heads, dim), dtype),
            offset: T.int32,
        ):
            with T.Kernel(64, heads, T.ceildiv(dim, 128), threads=128) as (row, head, tile):
                query = offset + row
                for lane in T.Parallel(128):
                    channel = tile * 128 + lane
                    if (query < total_q) & (channel < dim):
                        request = T.alloc_var("int32", 0)
                        for candidate in T.serial(batch):
                            if (query >= cu_q[candidate]) & (query < cu_q[candidate + 1]):
                                request = candidate
                        maximum = T.alloc_var("float32", -T.infinity("float32"))
                        total = T.alloc_var("float32", 0)
                        value = T.alloc_var("float32", 0)
                        if has_sinks:
                            maximum = sinks[head]
                            if maximum != -T.infinity("float32"):
                                total = 1
                        for key in T.serial(cu_k[request], cu_k[request + 1]):
                            score = scores[row, head, key]
                            if (score != -T.infinity("float32")) & (
                                maximum != T.infinity("float32")
                            ):
                                new_max = T.max(maximum, score)
                                factor = T.exp(maximum - new_max)
                                weight = T.exp(score - new_max)
                                value = value * factor + weight * T.cast(
                                    v[key, head // (heads // heads_kv), channel], "float32"
                                )
                                total = total * factor + weight
                                maximum = new_max
                        output[query, head, channel] = T.cast(
                            T.if_then_else(total > 0, value / total, T.float32(0)), dtype
                        )

        return main

    return build()


class MusaGQAVarlenKernel(Kernel, GQAVarlenFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16 output"
        if call.fuse_rope and (
            call.max_position is None
            or call.rotary_dim is None
            or call.rope_layout not in ("neox", "interleaved")
        ):
            return "requires valid RoPE table and layout"
        if call.heads_kv <= 0 or call.heads % call.heads_kv or call.dim <= 0:
            return "requires divisible query heads and positive dimensions"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.init_config()
        dtype = self.dtype_to_str(call.dtype)
        scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
        args = (
            call.batch,
            call.heads,
            call.heads_kv,
            call.dim,
            dtype,
            call.is_causal,
            scale,
            call.softcap or 0.0,
            call.window_size_left,
            call.window_size_right,
        )
        # The packed prefill path is the normal MUSA implementation.  Keep the
        # slab fallback factories lazy: constructing a tilelang.jit object here
        # compiles both fallback kernels even when packed prefill succeeds.
        self._scores_args = args
        self._reduce_args = (
            call.batch,
            call.heads,
            call.heads_kv,
            call.dim,
            dtype,
            call.has_sinks,
        )
        self.scores_kernel = None
        self.reduce_kernel = None
        self._packed_kernel = None
        self.key_rope = None
        self.dequant_kernel = None
        if call.is_fp8:
            dequant_args = (call.batch, call.heads, call.heads_kv, call.dim, dtype)
            self.dequant_kernel = (
                _dequantize(*dequant_args, call.rotary_dim, call.max_position, call.rope_layout)
                if call.fuse_rope
                else _dequantize_tokens(*dequant_args)
            )

    @property
    def default_config(self):
        return {}

    def forward(
        self,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        rope_cos=None,
        rope_sin=None,
        sinks=None,
    ):
        if self.call.is_fp8:
            q_out = torch.empty(q.shape, dtype=self.call.dtype, device=q.device)
            k_out = torch.empty(k.shape, dtype=self.call.dtype, device=k.device)
            v_out = torch.empty(v.shape, dtype=self.call.dtype, device=v.device)
            if q.shape[0] or k.shape[0]:
                rope_tables = (rope_cos, rope_sin) if self.call.fuse_rope else ()
                self.dequant_kernel(
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_kv,
                    q_scale,
                    k_scale,
                    v_scale,
                    *rope_tables,
                    q_out,
                    k_out,
                    v_out,
                )
            q, k, v = q_out, k_out, v_out
        packed = self._packed_prefill(
            q, k, v, cu_seqlens_q, cu_seqlens_kv, rope_cos, rope_sin, sinks
        )
        if packed is not None:
            return packed
        scores_kernel, reduce_kernel = self._ensure_slab_kernels()
        output = torch.empty_like(q)
        sink_values = (
            sinks
            if sinks is not None
            else torch.empty((self.call.heads,), dtype=torch.float32, device=q.device)
        )
        scores = torch.empty(
            (64, self.call.heads, k.shape[0]), dtype=torch.float32, device=q.device
        )
        for offset in range(0, q.shape[0], 64):
            if k.shape[0]:
                if self.call.fuse_rope and not self.call.is_fp8:
                    scores_kernel(
                        q, k, cu_seqlens_q, cu_seqlens_kv, rope_cos, rope_sin, scores, offset
                    )
                else:
                    scores_kernel(q, k, cu_seqlens_q, cu_seqlens_kv, scores, offset)
            reduce_kernel(scores, v, cu_seqlens_q, cu_seqlens_kv, sink_values, output, offset)
        return output

    def _ensure_slab_kernels(self):
        if self.scores_kernel is None:
            args = self._scores_args
            self.scores_kernel = (
                _scores_rope(
                    *args, self.call.max_position, self.call.rotary_dim, self.call.rope_layout
                )
                if self.call.fuse_rope and not self.call.is_fp8
                else _scores(*args)
            )
        if self.reduce_kernel is None:
            self.reduce_kernel = _reduce(*self._reduce_args)
        return self.scores_kernel, self.reduce_kernel

    def _packed_prefill(self, q, k, v, cu_q, cu_kv, rope_cos, rope_sin, sinks):
        """Run the packed call through the flash prefill kernel, or ``None`` to fall back.

        The slab path materializes a ``[slab, heads, total_kv]`` score buffer and pays two
        launches per sixty-four query rows; the packed prefill tiles the scan by KV blocks
        instead and covers the whole query range in one launch.
        """
        call = self.call
        if not q.shape[0] or not k.shape[0]:
            return None
        dtype = self.dtype_to_str(call.dtype)
        scale = call.dim**-0.5 if call.sm_scale is None else call.sm_scale
        if (
            call.arch == 31
            and call.is_causal
            and call.dim % 64 == 0
            and call.dim <= 128
            and not (call.has_sinks or call.fuse_rope or call.softcap)
            and scale > 0
        ):
            kv_head_order = call.heads > call.heads_kv and q.shape[0] < k.shape[0]
            block_m, block_n = 256, 128
            itemsize = call.dtype.itemsize
            query_tiles = (q.shape[0] + block_m - 1) // block_m
            wide_causal = (
                kv_head_order
                and not call.uses_sliding_window
                and call.dim * itemsize == 256
                and q.shape[0] >= 2 * block_m * call.batch
                and query_tiles * call.heads >= 2 * call.sm_count
                and ((block_m + 2 * block_n) * call.dim + block_m * block_n) * itemsize
                <= call.smem_budget
            )
            attention = permuted_prefill(
                call.batch,
                call.heads,
                call.heads_kv,
                call.dim,
                dtype,
                scale,
                call.window_size_left,
                kv_head_order=kv_head_order,
                direct_key=call.is_fp8 and kv_head_order and not wide_causal,
                wide=wide_causal,
                wide_panel=wide_causal,
                rectangular=wide_causal,
            )
            return attention(q, k, v, cu_q, cu_kv)
        if (
            call.arch == 31
            and not call.is_causal
            and call.dim % 8 == 0
            and call.dim % 64 != 0
            and call.dim <= 128
            and call.window_size_left < 0
            and call.window_size_right < 0
            and not (call.has_sinks or call.fuse_rope or call.softcap or call.is_fp8)
            and scale > 0
            and all(tensor.data_ptr() % 16 == 0 for tensor in (q, k, v))
        ):
            padded_dim = (call.dim + 63) // 64 * 64
            pad = pad_prefill_inputs(call.dim, padded_dim, dtype)
            wide = (
                call.batch == 1
                and (q.shape[0] // 256) * call.heads >= 2 * call.sm_count
                and ((256 + 2 * 64) * padded_dim + 256 * 64) * call.dtype.itemsize + 4096
                <= call.smem_budget
            )
            wide_panel = (
                wide
                and ((256 + 2 * 128) * padded_dim + 256 * 128) * call.dtype.itemsize
                <= call.smem_budget
            )
            attention = permuted_prefill(
                call.batch,
                call.heads,
                call.heads_kv,
                padded_dim,
                dtype,
                scale,
                -1,
                is_causal=False,
                output_dim=call.dim,
                wide=wide,
                wide_panel=wide_panel,
                direct_key=not wide,
            )
            qp, kp, vp = pad(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1))
            return attention(
                qp.view(-1, call.heads, padded_dim),
                kp.view(-1, call.heads_kv, padded_dim),
                vp.view(-1, call.heads_kv, padded_dim),
                cu_q,
                cu_kv,
            )
        try:
            if call.fuse_rope and not call.is_fp8:
                if rope_cos is None or rope_sin is None:
                    return None
                if self.key_rope is None:
                    key_rope = VarlenKeyRoPE(
                        self,
                        call.batch,
                        call.heads_kv,
                        call.dim,
                        call.max_position,
                        call.rotary_dim,
                        call.rope_layout,
                        dtype,
                        dtype,
                    )
                    key_rope.kernel = replace(
                        key_rope.kernel, target="musa", compile_flags=["-O3", "-DENABLE_BF16"]
                    )
                    self.key_rope = key_rope
                k = self.key_rope(k, cu_kv, rope_cos, rope_sin)
                splits = rope_split_plan(call, q, k)
                if splits:
                    return rope_split_decode(call, q, k, v, cu_q, cu_kv, rope_cos, rope_sin, splits)
                if (
                    call.arch == 31
                    and call.is_causal
                    and call.dim % 64 == 0
                    and call.dim <= 128
                    and not (call.has_sinks or call.softcap or call.uses_sliding_window)
                    and scale > 0
                ):
                    attention = permuted_prefill(
                        call.batch,
                        call.heads,
                        call.heads_kv,
                        call.dim,
                        dtype,
                        scale,
                        call.window_size_left,
                        rotary_dim=call.rotary_dim,
                        rope_layout=call.rope_layout,
                        max_position=call.max_position,
                    )
                    return attention(q, k, v, cu_q, cu_kv, rope_cos, rope_sin)
            if self._packed_kernel is None:
                self._packed_kernel = _gqa_prefill_varlen_fwd_kernel(
                    call.batch,
                    call.heads,
                    call.heads_kv,
                    call.dim,
                    call.is_causal,
                    call.sm_scale,
                    call.softcap or 0.0,
                    dtype,
                    call.window_size_left,
                    call.window_size_right,
                    call.fuse_rope and not call.is_fp8,
                    call.max_position if call.fuse_rope else 1,
                    call.rotary_dim if call.fuse_rope else 0,
                    call.rope_layout,
                    dtype,
                    call.has_sinks,
                )(32, 64, 1, 256 if call.dim > 2 * 128 else 128)
            attention = self._packed_kernel
            if sinks is None:
                sinks = torch.empty((call.heads,), dtype=torch.float32, device=q.device)
            if call.fuse_rope and not call.is_fp8:
                return attention(q, k, v, cu_q, cu_kv, rope_cos, rope_sin, sinks)
            return attention(q, k, v, cu_q, cu_kv, sinks)
        except (ValueError, RuntimeError):
            return None
