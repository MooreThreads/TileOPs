"""MUSA operators that need a different execution sequence, not just a kernel."""

import torch

from tileops._kernels.elementwise.call_spec import DropoutFwdInterface
from tileops._kernels.gemm import BMMFP8Call
from tileops._kernels.linear_attention.call_spec import KDACall
from tileops._ops.attention.block_index_prepare import BlockIndexPrepareFwdOp
from tileops._ops.attention.gqa.bwd import GQADenseBwdOp
from tileops._ops.attention.relu_index_scores import ReLUIndexScoresFwdOp
from tileops._ops.elementwise.dropout import DropoutFwdOp
from tileops._ops.gemm.bmm import BMMFP8FwdOp
from tileops._ops.linear_attention.kda import KDAFwdOp
from tileops._ops.sequence_modeling.gated_decode import (
    FusedGatedDeltaNetDecodeFwdOp,
    GatedResidualMixFwdOp,
    GatedResidualProjectionFwdOp,
    MoEResidualMergeFwdOp,
)
from tileops._ops.sequence_modeling.hyper_connection import HyperConnectionPostPreFwdOp
from tileops.backend import BUILTIN, OpNotAvailableError
from tileops.musa.kernels.attention import REGISTRY as ATTENTION_REGISTRY
from tileops.musa.kernels.attention.portable import MusaGQABwdKernel, MusaGQABwdPreprocessKernel
from tileops.musa.kernels.elementwise.dropout import DropoutKernel
from tileops.musa.kernels.gemm.bmm import MusaBMMFP8Kernel, MusaBMMFP8TransposeKernel
from tileops.musa.kernels.gemm.bmm_fp8_kn import BMMFP8KNFwdInterface, MusaBMMFP8KNKernel
from tileops.musa.kernels.linear_attention import REGISTRY as LINEAR_ATTENTION_REGISTRY
from tileops.musa.kernels.sequence_modeling import REGISTRY as SEQUENCE_MODELING_REGISTRY


class _MusaGQADenseBwdOp(GQADenseBwdOp):
    kernel_types = {
        "gqa_bwd_preprocess": MusaGQABwdPreprocessKernel,
        "gqa_bwd": MusaGQABwdKernel,
    }

    def __call__(self, do, q, k, v, o, lse):
        do, lse = do.contiguous(), lse.contiguous()
        backward = self.kernel_for("gqa_bwd", lambda: self._attention_call(q, k))
        fused = backward.forward_with_fused_preprocess(q, k, v, do, o, lse)
        if fused is not None:
            return fused
        return self.forward(do, q, k, v, o, lse)


class _MusaBMMFP8FwdOp(BMMFP8FwdOp):
    kernel_types = {
        "bmm_fp8": MusaBMMFP8Kernel,
        "bmm_fp8_transpose": MusaBMMFP8TransposeKernel,
        "bmm_fp8_kn": MusaBMMFP8KNKernel,
    }
    interfaces = {**BMMFP8FwdOp.interfaces, "bmm_fp8_kn": BMMFP8KNFwdInterface}

    def __call__(self, a, b, a_scale, b_scale):
        a = a.contiguous()
        b_kn = b.transpose(-2, -1) if self.trans_b else b
        if b_kn.is_contiguous():
            batch, m, k = a.shape
            try:
                direct = self.kernel_for(
                    "bmm_fp8_kn",
                    lambda: BMMFP8Call(
                        batch=batch,
                        m=m,
                        n=b_kn.shape[2],
                        k=k,
                        dtype=a.dtype,
                        out_dtype=self.out_dtype,
                        device=a.device,
                    ),
                )
            except OpNotAvailableError:
                pass
            else:
                return direct(a, b_kn, a_scale.reshape(1), b_scale.reshape(1))
        return self.forward(a, b, a_scale, b_scale)


class _MusaDropoutFwdOp(DropoutFwdOp):
    kernel_types = {"dropout": DropoutKernel}
    __call__ = DropoutFwdOp.forward

    def _philox_state(self, flat):
        if self.seed is not None:
            return self.seed, 0
        generator = torch.musa.default_generators[flat.device.index]
        offset = generator.get_offset()
        draws = max(flat.numel(), DropoutFwdInterface.MAX_DRAWS_PER_STREAM)
        generator.set_offset(offset + (draws + 3) // 4 * 4)
        seed = generator.initial_seed()
        return seed - (1 << 64) if seed >= 1 << 63 else seed, offset


class _MusaKDAFwdOp(KDAFwdOp):
    kernel_types = {
        f"{key}_musa": kernel for key, kernel in LINEAR_ATTENTION_REGISTRY["KDAFwdOp"].items()
    }

    def __call__(
        self,
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        A_log,
        dt_bias,
        state_indices,
        num_accepted_tokens,
    ):
        if num_accepted_tokens is None:
            return self.forward(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                cu_seqlens,
                cu_seqlens_cpu,
                A_log,
                dt_bias,
                state_indices=state_indices,
            )
        batch, seq_len, heads, dim_k = q.shape
        value_heads, dim_v = v.shape[2:]
        inputs = tuple(
            tensor.contiguous() if tensor is not None else None
            for tensor in (
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                cu_seqlens,
                cu_seqlens_cpu,
                A_log,
                dt_bias,
                state_indices,
                num_accepted_tokens,
            )
        )
        output, final_state = self.kernel_for(
            "kda",
            lambda: KDACall(
                batch=batch,
                seq_len=seq_len,
                sequences=batch if cu_seqlens is None else cu_seqlens.shape[0] - 1,
                heads=heads,
                value_heads=value_heads,
                dim_k=dim_k,
                dim_v=dim_v,
                dtype=q.dtype,
                scale=self.scale if self.scale is not None else dim_k**-0.5,
                has_initial_state=True,
                varlen=cu_seqlens is not None,
                state_v_first=self.state_v_first,
                l2norm=self.use_qk_l2norm_in_kernel,
                gate_in_kernel=self.use_gate_in_kernel,
                beta_sigmoid=self.use_beta_sigmoid_in_kernel,
                allow_neg_eigval=self.allow_neg_eigval,
                lower_bound=self.lower_bound,
                has_dt_bias=dt_bias is not None,
                pooled=True,
                rollback=True,
                device=q.device,
            ),
        )(*inputs)
        if final_state is not initial_state:
            initial_state.copy_(final_state)
        return output, initial_state


def _build(op_type):
    def build(*_specs, **params):
        return op_type(**params, target=BUILTIN)

    return build


def _kernel_op_builder(op_type):
    # The public op already checked and records the call. Its backend implementation
    # runs forward directly, so it does not create a second, unowned public boundary.
    implementation = type(
        f"_Musa{op_type.__name__}",
        (op_type,),
        {
            "__module__": __name__,
            "__call__": op_type.forward,
            "kernel_types": {**ATTENTION_REGISTRY, **SEQUENCE_MODELING_REGISTRY}[op_type.__name__],
        },
    )
    return _build(implementation)


KERNEL_OP_BUILDERS = {
    op.__name__: _kernel_op_builder(op)
    for op in (
        BlockIndexPrepareFwdOp,
        ReLUIndexScoresFwdOp,
        HyperConnectionPostPreFwdOp,
        GatedResidualMixFwdOp,
        GatedResidualProjectionFwdOp,
        FusedGatedDeltaNetDecodeFwdOp,
        MoEResidualMergeFwdOp,
    )
}

TARGET_BUILDERS = {
    "BMMFP8FwdOp": _build(_MusaBMMFP8FwdOp),
    "DropoutFwdOp": _build(_MusaDropoutFwdOp),
    "GQADenseBwdOp": _build(_MusaGQADenseBwdOp),
    "KDAFwdOp": _build(_MusaKDAFwdOp),
}
