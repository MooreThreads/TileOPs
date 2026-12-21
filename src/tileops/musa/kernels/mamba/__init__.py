from tileops._ops.mamba import Mamba2FwdOp, SSDRecurrentFwdOp
from tileops.musa.kernels.mamba._base import MusaMambaKernel
from tileops.musa.kernels.mamba.causal_conv1d import (
    MusaCausalConv1dKernel,
    MusaCausalConv1dUpdateKernel,
)
from tileops.musa.kernels.mamba.chunk_state import MusaSSDChunkStateFwdKernel
from tileops.musa.kernels.mamba.coupling import MusaSSDChunkCouplingKernel
from tileops.musa.kernels.mamba.scan import MusaSSDChunkScanFwdKernel
from tileops.musa.kernels.mamba.selective_scan import (
    MusaSelectiveScanChunkKernel,
    MusaSelectiveScanStepKernel,
)

_OPS = (Mamba2FwdOp, SSDRecurrentFwdOp)


def _kernels(op_cls):
    types = op_cls.kernel_types
    general = next((key for key, base in types.items() if base.general), None)
    kernels = {}
    for key, base in types.items():
        preferred = {f"{name}_musa" for name in base.preferred_over}
        if general is not None:
            preferred.add(f"{general}_musa" if key != general else general)
        kernels[key] = type(
            base.__name__,
            (MusaMambaKernel, base),
            {"general": False, "preferred_over": frozenset(preferred)},
        )
    return kernels


REGISTRY = {op.__name__: _kernels(op) for op in _OPS}
REGISTRY["Mamba2FwdOp"]["ssd_chunk_state_fwd"] = MusaSSDChunkStateFwdKernel
REGISTRY["Mamba2FwdOp"]["ssd_chunk_coupling"] = MusaSSDChunkCouplingKernel
REGISTRY["Mamba2FwdOp"]["ssd_chunk_scan_fwd"] = MusaSSDChunkScanFwdKernel
REGISTRY["CausalConv1dFwdOp"] = {"causal_conv1d": MusaCausalConv1dKernel}
REGISTRY["CausalConv1dUpdateFwdOp"] = {"causal_conv1d_update": MusaCausalConv1dUpdateKernel}
REGISTRY["SelectiveScanFwdOp"] = {
    "selective_scan_chunk": MusaSelectiveScanChunkKernel,
    "selective_scan_step": MusaSelectiveScanStepKernel,
}
