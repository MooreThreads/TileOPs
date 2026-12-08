from dataclasses import replace

from tileops._kernels.build_target import CUDA_COMPILE_FLAGS


class MusaPoolKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]


def musa_pool_program(builder):
    def build(spec, dtype):
        program = builder(spec, dtype)
        flags = [flag for flag in program.compile_flags if flag not in CUDA_COMPILE_FLAGS]
        return replace(program, target="musa", compile_flags=["-O3", *flags])

    return build


class MusaAdaptivePoolKernel(MusaPoolKernel):
    def init_config(self, config=None):
        if self.kernel.target != "musa":
            self.kernel = replace(
                self.kernel, target="musa", compile_flags=["-O3", "-DENABLE_BF16"]
            )
        super().init_config(config)
