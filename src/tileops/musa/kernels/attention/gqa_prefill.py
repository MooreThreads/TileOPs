import dataclasses

import torch

from tileops._kernels.attention.gqa.dense_prefill import GQADensePrefillFwdKernel
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.attention.gqa_dequant import gqa_dequant
from tileops.musa.kernels.attention.gqa_prefill_dense import (
    dense_prefill,
    packed_dense_prefill,
    packed_dense_prefill_block_n,
    packed_dense_prefill_splits,
    short_packed_dense_prefill,
    use_dense_prefill,
)
from tileops.musa.kernels.attention.gqa_prefill_dense_split import packed_dense_prefill_split
from tileops.musa.kernels.attention.gqa_prefill_varlen import _gqa_prefill_varlen_fwd_kernel
from tileops.musa.kernels.attention.gqa_rope import gqa_rope


class MusaGQAPrefillKernel(GQADensePrefillFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    preferred_over = frozenset({"gqa_dense_decode_musa"})

    @classmethod
    def refusal(cls, call):
        if call.return_lse:
            return "LSE is not implemented"
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        return super().refusal(dataclasses.replace(call, has_sinks=False, is_fp8=False))

    @classmethod
    def entry_for(cls, call):
        identity, _ = super().entry_for(call)
        return (identity, call.has_sinks), lambda: cls(call)

    def __init__(self, call):
        Kernel.__init__(self, device_index=call.device_index)
        self.call = call
        self.dtype = call.dtype
        self.kernel = _gqa_prefill_varlen_fwd_kernel(
            call.batch,
            call.heads,
            call.heads_kv,
            call.dim,
            call.is_causal,
            call.sm_scale,
            call.softcap,
            self.dtype_str,
            call.window_size_left,
            call.window_size_right,
            has_sinks=call.has_sinks,
        )
        self.rope = None
        self.init_config()
        self.rope_program = None
        self.dequant_program = None
        self.dense_program = None
        short_packed = short_packed_dense_prefill(call)
        if short_packed or use_dense_prefill(call):
            args = (
                call.batch,
                call.max_seqlen_q,
                call.seqlen_kv,
                call.heads,
                call.heads_kv,
                call.dim,
                self.dtype_str,
                call.dim**-0.5 if call.sm_scale is None else call.sm_scale,
            )
            if short_packed:
                self.dense_program = packed_dense_prefill(*args, short=True)
            else:
                splits = packed_dense_prefill_splits(call)
                if splits > 1:
                    self.dense_program = packed_dense_prefill_split(
                        *args, splits, block_n=packed_dense_prefill_block_n(call, splits)
                    )
                elif splits:
                    self.dense_program = packed_dense_prefill(
                        *args, block_n=packed_dense_prefill_block_n(call, splits)
                    )
                else:
                    self.dense_program = dense_prefill(*args)
        if call.is_fp8:
            self.dequant_program = gqa_dequant(
                call.batch,
                call.max_seqlen_q,
                call.seqlen_kv,
                call.heads,
                call.heads_kv,
                call.dim,
                self.dtype_str,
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
                self.dtype_str,
            )

    @property
    def default_config(self):
        return {"block_m": 32, "block_n": 64, "num_stages": 1, "threads": 128}

    @property
    def autotune_supply_prog(self):
        call = self.call

        def supply(params):
            if len(params) != 6:
                raise ValueError("unexpected dense prefill program input count")
            q_shape = (call.batch * call.max_seqlen_q, call.heads, call.dim)
            kv_shape = (call.batch * call.seqlen_kv, call.heads_kv, call.dim)
            tensors = [
                torch.randn(shape, dtype=call.dtype, device=call.device)
                for shape in (q_shape, kv_shape, kv_shape)
            ]
            offsets = torch.arange(call.batch + 1, dtype=torch.int32, device=call.device)
            return [
                *tensors,
                offsets * call.max_seqlen_q,
                offsets * call.seqlen_kv,
                torch.zeros(call.heads, dtype=torch.float32, device=call.device),
            ]

        return supply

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
        if self.dequant_program is not None:
            q_dequant, k_dequant, v_dequant = self.dequant_program(
                q.flatten(), k.flatten(), v.flatten(), q_scale, k_scale, v_scale
            )
            q, k, v = q_dequant.reshape_as(q), k_dequant.reshape_as(k), v_dequant.reshape_as(v)
        if self.rope_program is not None:
            q_rot, k_rot = self.rope_program(q.flatten(), k.flatten(), rope_cos, rope_sin)
            q, k = q_rot.reshape_as(q), k_rot.reshape_as(k)
        if self.dense_program is not None:
            return self.dense_program(q, k, v)
        attention, _ = self.program(self._compile)
        cu_q = torch.arange(q.shape[0] + 1, device=q.device, dtype=torch.int32) * q.shape[1]
        cu_kv = torch.arange(k.shape[0] + 1, device=k.device, dtype=torch.int32) * k.shape[1]
        if sinks is None:
            sinks = torch.empty(q.shape[2], dtype=torch.float32, device=q.device)
        output = attention(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), cu_q, cu_kv, sinks)
        return output.reshape_as(q)
