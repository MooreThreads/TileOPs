"""Compose MUSA kernels for the post/pre seam without Hopper synchronization."""

import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.sequence_modeling.hyper_connection import HyperConnectionPostPreKernel
from tileops._kernels.sequence_modeling.hyper_connection.call_spec import (
    HyperConnectionPostCall,
    HyperConnectionPreCall,
)
from tileops.musa.kernels.norm import RMSNormKernel
from tileops.musa.kernels.sequence_modeling.hyper_connection import MusaHyperConnectionPreKernel
from tileops.musa.kernels.sequence_modeling.hyper_connection_post import (
    HyperConnectionPostVectorKernel,
)


class _MusaPostKernel(HyperConnectionPostVectorKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]


class MusaHyperConnectionPostPreKernel(HyperConnectionPostPreKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def __init__(self, call):
        Kernel.__init__(self, device_index=call.device_index)
        self.post = _MusaPostKernel(
            HyperConnectionPostCall(
                device=call.device,
                n=call.n,
                c=call.c,
                mix_dtype=call.mix_dtype,
            )
        )
        self.pre = MusaHyperConnectionPreKernel(
            HyperConnectionPreCall(
                device=call.device,
                n=call.n,
                c=call.c,
                rms_eps=call.rms_eps,
                hc_pre_eps=call.hc_pre_eps,
                hc_sinkhorn_eps=call.hc_sinkhorn_eps,
                hc_post_mult_value=call.hc_post_mult_value,
                sinkhorn_repeat=call.sinkhorn_repeat,
            )
        )
        self.norm = RMSNormKernel(call.c, call.norm_eps, torch.bfloat16)

    def forward(
        self, x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight
    ):
        residual_out = self.post(x, residual, post_layer_mix, comb_res_mix)
        post, comb, layer = self.pre(residual_out, fn, hc_scale, hc_base)
        return (
            residual_out,
            post.to(post_layer_mix.dtype),
            comb.to(comb_res_mix.dtype),
            self.norm(layer, norm_weight),
        )
