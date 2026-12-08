"""MUSA wrappers for the selective scan kernels."""

from tileops._kernels.mamba.selective_scan import (
    SelectiveScanChunkKernel,
    SelectiveScanStepKernel,
)
from tileops.musa.kernels.mamba.selective_scan_body import musa_selective_scan_chunk_kernel
from tileops.musa.kernels.mamba.step_body import musa_selective_scan_step_kernel

__all__ = ["MusaSelectiveScanChunkKernel", "MusaSelectiveScanStepKernel"]


class MusaSelectiveScanStepKernel(SelectiveScanStepKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    preferred_over = frozenset({"selective_scan_chunk_musa"})
    _builder = staticmethod(musa_selective_scan_step_kernel)

    def request_tune(self) -> None:
        return None


class MusaSelectiveScanChunkKernel(SelectiveScanChunkKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    _builder = staticmethod(musa_selective_scan_chunk_kernel)

    def request_tune(self) -> None:
        return None
