import functools
import math

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import GQADenseFwdInterface
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.attention.gqa_decode_mma import decode_mma
from tileops.musa.kernels.attention.gqa_decode_mma_features import DECODE_BLOCK_M
from tileops.musa.kernels.attention.gqa_decode_mma_features import decode_mma as decode_mma_features
from tileops.musa.kernels.attention.gqa_decode_roles import ROLE_PANEL, role_decode
from tileops.musa.kernels.attention.gqa_dequant import gqa_dequant
from tileops.musa.kernels.attention.gqa_prefill_lse import (
    aligned_lse_prefill,
    aligned_lse_prefill_block_m,
)
from tileops.musa.kernels.attention.gqa_prefill_varlen import _gqa_prefill_varlen_fwd_kernel
from tileops.musa.kernels.attention.gqa_rope import gqa_rope


@functools.lru_cache(maxsize=64)
def _gqa_decode(
    heads,
    heads_kv,
    dim,
    dtype,
    sm_scale,
    softcap,
    window_left,
    window_right,
    causal,
    return_lse,
    has_sinks,
    is_fp8,
):
    block = 16
    dim_pad = tilelang.next_power_of_2(dim)
    group_size = heads // heads_kv
    input_dtype = "float8_e4m3fn" if is_fp8 else dtype

    @tilelang.jit(out_idx=[])
    def build():
        batch = T.dynamic("batch")
        seq_q = T.dynamic("seq_q")
        seq_kv = T.dynamic("seq_kv")
        q_stride_b, q_stride_s, q_stride_h, q_stride_d = T.dynamic(
            "q_stride_b, q_stride_s, q_stride_h, q_stride_d"
        )
        k_stride_b, k_stride_s, k_stride_h, k_stride_d = T.dynamic(
            "k_stride_b, k_stride_s, k_stride_h, k_stride_d"
        )
        v_stride_b, v_stride_s, v_stride_h, v_stride_d = T.dynamic(
            "v_stride_b, v_stride_s, v_stride_h, v_stride_d"
        )

        @T.prim_func
        def main(
            q: T.StridedTensor(
                (batch, seq_q, heads, dim),
                (q_stride_b, q_stride_s, q_stride_h, q_stride_d),
                input_dtype,
            ),
            k: T.StridedTensor(
                (batch, seq_kv, heads_kv, dim),
                (k_stride_b, k_stride_s, k_stride_h, k_stride_d),
                input_dtype,
            ),
            v: T.StridedTensor(
                (batch, seq_kv, heads_kv, dim),
                (v_stride_b, v_stride_s, v_stride_h, v_stride_d),
                input_dtype,
            ),
            output: T.Tensor((batch, seq_q, heads, dim), dtype),
            lse: T.Tensor((batch, heads, seq_q), "float32"),
            sinks: T.Tensor((heads,), "float32"),
            q_scale: T.Tensor((batch, heads_kv), "float32"),
            k_scale: T.Tensor((batch, heads_kv), "float32"),
            v_scale: T.Tensor((batch, heads_kv), "float32"),
        ):
            with T.Kernel(batch, heads, seq_q, threads=32) as (batch_index, head, query):
                scores = T.alloc_fragment((block,), "float32")
                # Map adjacent lanes to channels for coalesced Q/K/V loads.
                products = T.alloc_fragment((block, dim_pad), "float32")
                values = T.alloc_fragment((block, dim_pad), "float32")
                value_sum = T.alloc_fragment((dim_pad,), "float32")
                chunk_max = T.alloc_fragment((1,), "float32")
                chunk_sum = T.alloc_fragment((1,), "float32")
                accum = T.alloc_fragment((dim_pad,), "float32")
                total = T.alloc_var("float32", 0)
                maximum = T.alloc_var("float32", -T.infinity("float32"))
                sink_infinite = T.alloc_var("bool", False)
                if has_sinks:
                    sink_infinite = sinks[head] == T.infinity("float32")
                    maximum = T.if_then_else(sink_infinite, T.float32(0), sinks[head])
                    total = T.if_then_else(
                        maximum == -T.infinity("float32"), T.float32(0), T.float32(1)
                    )
                T.clear(accum)
                for chunk in T.serial(T.ceildiv(seq_kv, block)):
                    for index, channel in T.Parallel(block, dim_pad):
                        position = chunk * block + index
                        valid = T.alloc_var("bool", (position < seq_kv) & (channel < dim))
                        if causal:
                            valid = valid & (position <= query + seq_kv - seq_q)
                        if window_left >= 0:
                            valid = valid & (position >= query + seq_kv - seq_q - window_left)
                        if window_right >= 0:
                            valid = valid & (position <= query + seq_kv - seq_q + window_right)
                        products[index, channel] = T.float32(0)
                        if valid:
                            q_value = T.cast(q[batch_index, query, head, channel], "float32")
                            k_value = T.cast(
                                k[batch_index, position, head // group_size, channel], "float32"
                            )
                            if is_fp8:
                                q_value = T.cast(
                                    T.cast(
                                        q_value * q_scale[batch_index, head // group_size], dtype
                                    ),
                                    "float32",
                                )
                                k_value = T.cast(
                                    T.cast(
                                        k_value * k_scale[batch_index, head // group_size], dtype
                                    ),
                                    "float32",
                                )
                            products[index, channel] = q_value * k_value
                    T.reduce_sum(products, scores, dim=1)
                    for index in T.Parallel(block):
                        position = chunk * block + index
                        valid = T.alloc_var("bool", position < seq_kv)
                        if causal:
                            valid = valid & (position <= query + seq_kv - seq_q)
                        if window_left >= 0:
                            valid = valid & (position >= query + seq_kv - seq_q - window_left)
                        if window_right >= 0:
                            valid = valid & (position <= query + seq_kv - seq_q + window_right)
                        score = T.alloc_var("float32", scores[index] * T.float32(sm_scale))
                        if softcap > 0:
                            score = T.float32(softcap) * T.tanh(score / T.float32(softcap))
                        scores[index] = T.if_then_else(valid, score, -T.infinity("float32"))
                    T.reduce_max(scores, chunk_max, dim=0)
                    new_max = T.max(maximum, chunk_max[0])
                    old_factor = T.if_then_else(
                        maximum == -T.infinity("float32"), T.float32(0), T.exp(maximum - new_max)
                    )
                    for index in T.Parallel(block):
                        scores[index] = T.if_then_else(
                            scores[index] == -T.infinity("float32"),
                            T.float32(0),
                            T.exp(scores[index] - new_max),
                        )
                    T.reduce_sum(scores, chunk_sum, dim=0)
                    for index, channel in T.Parallel(block, dim_pad):
                        position = chunk * block + index
                        values[index, channel] = T.float32(0)
                        if (position < seq_kv) & (channel < dim):
                            v_value = T.cast(
                                v[batch_index, position, head // group_size, channel], "float32"
                            )
                            if is_fp8:
                                v_value = T.cast(
                                    T.cast(
                                        v_value * v_scale[batch_index, head // group_size], dtype
                                    ),
                                    "float32",
                                )
                            values[index, channel] = scores[index] * v_value
                    T.reduce_sum(values, value_sum, dim=0)
                    for channel in T.Parallel(dim_pad):
                        accum[channel] = accum[channel] * old_factor + value_sum[channel]
                    total = total * old_factor + chunk_sum[0]
                    maximum = new_max
                for channel in T.Parallel(dim_pad):
                    if channel < dim:
                        output[batch_index, query, head, channel] = T.cast(
                            T.if_then_else(sink_infinite, T.float32(0), accum[channel] / total),
                            dtype,
                        )
                if return_lse:
                    lse[batch_index, head, query] = maximum + T.log(total)

        return main

    return build()


class MusaGQADecodeKernel(Kernel, GQADenseFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.seqlen_kv <= 0 or call.max_seqlen_q > call.seqlen_kv:
            return "requires nonempty KV and query length no greater than KV length"
        if call.return_lse and (call.window_size_left >= 0 or call.window_size_right >= 0):
            return "windowed log-sum-exp is not implemented"
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.use_prefill = (
            call.max_seqlen_q == 1
            and not call.return_lse
            and not call.is_fp8
            and not call.fuse_rope
            and 32 <= call.dim <= 256
            and call.dim % 16 == 0
        )
        group = call.heads // call.heads_kv
        head_tiles = call.batch * call.heads_kv
        self.use_streaming = self.use_prefill and (
            call.has_sinks
            or bool(call.softcap)
            or call.window_size_left >= 0
            or (group <= DECODE_BLOCK_M and head_tiles >= 2 * call.sm_count)
        )
        self.use_dense_role = (
            call.arch == 31
            and self.use_prefill
            and not call.has_sinks
            and not call.softcap
            and call.window_size_left < 0
            and call.window_size_right < 0
            and call.dim % ROLE_PANEL == 0
            and call.dim <= 2 * ROLE_PANEL
            and head_tiles * tilelang.cdiv(group, DECODE_BLOCK_M) >= 2 * call.sm_count
            and (group <= DECODE_BLOCK_M or call.seqlen_kv <= 32 * ROLE_PANEL)
        )
        # A log-sum-exp call keeps the general per-query loop unless the packed flash
        # prefill can run it: that kernel scans the keys in tiles and writes the row's
        # log-sum-exp from the same online softmax state the output comes from.
        self.use_flash_lse = (
            call.return_lse
            and not call.is_fp8
            and not call.fuse_rope
            and not call.has_sinks
            and not call.softcap
            and call.window_size_left < 0
            and call.window_size_right < 0
            and 32 <= call.dim <= 256
            and call.dim % 16 == 0
        )
        self.lse_block_m = aligned_lse_prefill_block_m(call) if self.use_flash_lse else 0
        self.init_config()
        self.kernel = self._compile(self.default_config)
        self.rope_program = None
        self.dequant_program = None
        if call.fuse_rope and call.is_fp8:
            self.dequant_program = gqa_dequant(
                call.batch,
                call.max_seqlen_q,
                call.seqlen_kv,
                call.heads,
                call.heads_kv,
                call.dim,
                "float16" if call.dtype == torch.float16 else "bfloat16",
            )
        if call.fuse_rope:
            self.rope_program = gqa_rope(
                call.batch,
                call.heads,
                call.heads_kv,
                call.max_seqlen_q,
                call.seqlen_kv,
                call.dim,
                call.max_position,
                call.rotary_dim,
                call.rope_layout,
                "float16" if call.dtype == torch.float16 else "bfloat16",
            )

    @property
    def default_config(self):
        return {}

    def _compile(self, cfg):
        call = self.call
        dtype = "float16" if call.dtype == torch.float16 else "bfloat16"
        scale = call.sm_scale if call.sm_scale is not None else 1.0 / math.sqrt(call.dim)
        if self.use_streaming:
            return decode_mma_features(
                call.batch,
                call.heads_kv,
                call.heads // call.heads_kv,
                call.dim,
                dtype,
                scale,
                call.softcap or 0.0,
                call.window_size_left,
                call.window_size_right,
                call.has_sinks,
                call.smem_budget,
                arch=call.arch,
            )
        if self.lse_block_m:
            return aligned_lse_prefill(
                call.batch,
                call.max_seqlen_q,
                call.seqlen_kv,
                call.heads,
                call.heads_kv,
                call.dim,
                dtype,
                scale,
                self.lse_block_m,
            )
        if self.use_flash_lse:
            return _gqa_prefill_varlen_fwd_kernel(
                call.batch,
                call.heads,
                call.heads_kv,
                call.dim,
                call.is_causal,
                call.sm_scale,
                0.0,
                dtype,
                -1,
                -1,
                False,
                1,
                0,
                "neox",
                dtype,
                False,
                True,
            )(32, 64, 1, 128)
        if self.use_prefill:
            return decode_mma(
                call.batch,
                call.heads_kv,
                call.heads // call.heads_kv,
                call.dim,
                dtype,
                scale,
                call.seqlen_kv,
                call.sm_count,
                call.smem_budget,
            )
        return _gqa_decode(
            call.heads,
            call.heads_kv,
            call.dim,
            dtype,
            scale,
            call.softcap or 0.0,
            call.window_size_left,
            call.window_size_right,
            call.is_causal,
            call.return_lse,
            call.has_sinks,
            call.is_fp8 and not call.fuse_rope,
        )

    def _compile_dense_role(self, cfg):
        call = self.call
        dtype = "float16" if call.dtype == torch.float16 else "bfloat16"
        scale = call.sm_scale if call.sm_scale is not None else 1.0 / math.sqrt(call.dim)
        return role_decode(
            call.batch,
            call.heads_kv,
            call.heads // call.heads_kv,
            call.dim,
            dtype,
            scale,
            0.0,
            -1,
            -1,
            False,
            call.smem_budget,
            True,
            burst=True,
        )

    def forward(
        self,
        q,
        k,
        v,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        rope_cos=None,
        rope_sin=None,
        sinks=None,
    ):
        if self.lse_block_m:
            return self.kernel(q, k, v)
        if self.use_flash_lse:
            batch, seq_q, heads, dim = q.shape
            seq_kv = k.shape[1]
            cu_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * seq_q
            cu_kv = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * seq_kv
            sink_values = torch.empty((heads,), dtype=torch.float32, device=q.device)
            output, lse = self.kernel(
                q.reshape(batch * seq_q, heads, dim).contiguous(),
                k.reshape(batch * seq_kv, k.shape[2], dim).contiguous(),
                v.reshape(batch * seq_kv, v.shape[2], dim).contiguous(),
                cu_q,
                cu_kv,
                sink_values,
            )
            return (
                output.view(batch, seq_q, heads, dim),
                lse.view(batch, seq_q, heads).permute(0, 2, 1).contiguous(),
            )
        if self.use_dense_role and all(
            kv.is_contiguous() and kv.data_ptr() % VECTOR_ACCESS_BYTES == 0 for kv in (k, v)
        ):
            sink_buffer = torch.empty(self.call.heads, dtype=torch.float32, device=q.device)
            return self.program(self._compile_dense_role)(q, k, v, sink_buffer)
        if self.use_streaming:
            sink_buffer = (
                sinks
                if sinks is not None
                else torch.empty(self.call.heads, dtype=torch.float32, device=q.device)
            )
            return self.kernel(q, k, v, sink_buffer)
        if self.use_prefill:
            return self.kernel(q, k, v)
        if self.dequant_program is not None:
            q_dequant, k_dequant, v_dequant = self.dequant_program(
                q.flatten(), k.flatten(), v.flatten(), q_scale, k_scale, v_scale
            )
            q, k, v = q_dequant.reshape_as(q), k_dequant.reshape_as(k), v_dequant.reshape_as(v)
        if self.rope_program is not None:
            q_rot, k_rot = self.rope_program(q.flatten(), k.flatten(), rope_cos, rope_sin)
            q, k = q_rot.reshape_as(q), k_rot.reshape_as(k)
        out = torch.empty(q.shape, dtype=self.call.dtype, device=q.device)
        lse = torch.empty(
            (q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32, device=q.device
        )
        if sinks is None:
            sinks = torch.empty(q.shape[2], dtype=torch.float32, device=q.device)
        if q_scale is None:
            q_scale = k_scale = v_scale = torch.empty(
                (q.shape[0], self.call.heads_kv), dtype=torch.float32, device=q.device
            )
        self.kernel(q, k, v, out, lse, sinks, q_scale, k_scale, v_scale)
        return (out, lse) if self.call.return_lse else out
