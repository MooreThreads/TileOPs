from dataclasses import replace

import torch

from tileops._kernels.fft import FFTC2CFourStepKernel, FFTC2COneCTAKernel
from tileops._kernels.fft.plans import FFT_NARROW_PLANS, FFT_PLANS
from tileops.musa.kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops.musa.kernels.fft.radix2 import MusaStagedFFTKernel


def register_fft_plans():
    """Extend the import-time FFT plan tables with the MUSA architectures they fit."""
    for arch, shared_bytes in BLOCK_SHARED_BYTES_OPT_IN.items():
        for key, plan in FFT_PLANS.items():
            if arch not in plan.archs and plan.default_smem_bytes <= shared_bytes:
                FFT_PLANS[key] = replace(plan, archs=(*plan.archs, arch))
        for key, plan in FFT_NARROW_PLANS.items():
            if (
                arch not in FFT_PLANS[key].archs
                and arch not in plan.archs
                and plan.default_smem_bytes <= shared_bytes
            ):
                FFT_NARROW_PLANS[key] = replace(plan, archs=(*plan.archs, arch))


class MusaFFTC2COneCTAKernel(FFTC2COneCTAKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = replace(self.kernel, target="musa", compile_flags=["-O3"])

    @property
    def autotune_supply_prog(self):
        def supply(params):
            real = torch.float32 if self.dtype == torch.complex64 else torch.float64
            device = torch.device(
                "musa",
                self.device_index if self.device_index is not None else torch.musa.current_device(),
            )
            x_pair = torch.randn(1024, self.n, 2, dtype=real, device=device)
            return [
                x_pair,
                torch.randn(self.n, 2, dtype=real, device=device),
                torch.randn(max(1, self.n // 256), 2, dtype=real, device=device),
                torch.empty_like(x_pair),
            ]

        return supply


class MusaFFTC2CFourStepKernel(FFTC2CFourStepKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = tuple(
            replace(builder, target="musa", compile_flags=["-O3"]) for builder in self.kernel
        )

    def _sub_kernel_supply(self, index):
        nf, _lanes, extent, twrows, r_last = self.plan.geometry(index)
        passes = len(self.plan.radix[index])
        real = torch.float32 if self.dtype == torch.complex64 else torch.float64
        batch = max(1, (256 << 20) // (self.n * (8 if real is torch.float32 else 16)))

        def supply(params):
            device = torch.device(
                "musa",
                self.device_index if self.device_index is not None else torch.musa.current_device(),
            )
            buf = torch.randn(batch, self.n, 2, dtype=real, device=device)
            tables = [torch.randn(nf, 2, dtype=real, device=device)]
            if passes == 3:
                tables.append(torch.randn(r_last, 2, dtype=real, device=device))
            if twrows:
                tables.append(torch.randn(twrows, extent, 2, dtype=real, device=device))
            return [buf, *tables, torch.empty_like(buf)]

        return supply


REGISTRY = {
    "FFTC2CFwdOp": {
        "one_cta": MusaFFTC2COneCTAKernel,
        "four_step": MusaFFTC2CFourStepKernel,
        "staged": MusaStagedFFTKernel,
    },
}
