"""Packed MUSA MLA backward, using request-local native GEMM tiles."""

from tileops._kernels.attention.call_spec import MLAVarlenBwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.attention.mla_dense_bwd import _backward
from tileops.musa.kernels.attention.mla_varlen_bwd_key_owner import backward as _key_owner_backward


class MusaMLAVarlenBwdKernel(Kernel, MLAVarlenBwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def __init__(self, call):
        super().__init__()
        self.call = call

    def forward(self, q, k, v, o, do, lse, cu_seqlens_q, cu_seqlens_kv):
        causal = self.call.is_causal
        scale = self.call.sm_scale if self.call.sm_scale is not None else q.shape[-1] ** -0.5
        if q.shape[-1] == 192 and v.shape[-1] == 128 and q.shape[0] and k.shape[0]:
            return _key_owner_backward(
                q, k, v, o, do, lse, cu_seqlens_q, cu_seqlens_kv, causal, scale
            )
        return _backward(
            q,
            k,
            v,
            o,
            do,
            lse,
            cu_seqlens_q,
            cu_seqlens_kv,
            self.call.batch,
            causal,
            scale,
            True,
        )
