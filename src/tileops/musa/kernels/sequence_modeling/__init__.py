from dataclasses import replace

from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.sequence_modeling.engram import (
    EngramDecodeKernel as _EngramDecodeKernel,
)
from tileops._kernels.sequence_modeling.engram import (
    EngramGateConvFwdKernel as _EngramGateConvFwdKernel,
)
from tileops._kernels.sequence_modeling.ngram_hash import NGramHashKernel
from tileops.musa.kernels.sequence_modeling.engram_decode import split_projection
from tileops.musa.kernels.sequence_modeling.engram_gate_conv_bwd import (
    MusaEngramGateConvBwdKernel as _EngramGateConvBwdKernel,
)
from tileops.musa.kernels.sequence_modeling.hyper_connection import MusaHyperConnectionPreKernel
from tileops.musa.kernels.sequence_modeling.hyper_connection_head import (
    HyperConnectionHeadSplitKernel,
)
from tileops.musa.kernels.sequence_modeling.hyper_connection_post import (
    HyperConnectionPostVectorKernel,
)


class MusaSequenceModelingKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]


def _musa_engram_jit(kernel):
    return replace(kernel, target="musa", compile_flags=["-O3", "-DENABLE_BF16"])


class MusaHyperConnectionHeadKernel(MusaSequenceModelingKernel, HyperConnectionHeadSplitKernel):
    pass


class MusaHyperConnectionPostKernel(MusaSequenceModelingKernel, HyperConnectionPostVectorKernel):
    pass


class MusaNGramHashKernel(MusaSequenceModelingKernel, NGramHashKernel):
    pass


class EngramGateConvFwdKernel(MusaSequenceModelingKernel, _EngramGateConvFwdKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = _musa_engram_jit(self.kernel)

    @property
    def autotune_configs(self):
        return [{"threads": threads} for threads in (128, 256)]


class EngramGateConvBwdKernel(MusaSequenceModelingKernel, _EngramGateConvBwdKernel):
    @property
    def autotune_configs(self):
        return [{"threads": threads} for threads in (128, 256)]


class EngramDecodeKernel(MusaSequenceModelingKernel, _EngramDecodeKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_jit = _musa_engram_jit(self.step_jit)

    @property
    def default_config(self):
        return {"step_threads": 128}

    @property
    def autotune_configs(self):
        return [{"threads": threads} for threads in (128, 256, 512)]

    def autotune(self, warmup=25, rep=50):
        step = self.tune_jit_kernel(
            self.step_jit,
            self.autotune_configs,
            warmup=warmup,
            rep=rep,
            seed_config={"threads": self.default_config["step_threads"]},
            supply_prog=None,
        )
        self._publish_tuned({"step_threads": step.config["threads"]})

    def _compile(self, cfg):
        projection = split_projection(
            self.batch, self.d_mem, self.d_padded, self.max_conv_len, self.dtype_str
        )
        return projection, CompiledProgram(self.step_jit(cfg["step_threads"]))


REGISTRY = {
    "HyperConnectionHeadFwdOp": {"hyper_connection_head": MusaHyperConnectionHeadKernel},
    "HyperConnectionPostFwdOp": {"hyper_connection_post": MusaHyperConnectionPostKernel},
    "HyperConnectionPreFwdOp": {"hyper_connection_pre": MusaHyperConnectionPreKernel},
    "EngramGateConvFwdOp": {"engram_gate_conv_fwd": EngramGateConvFwdKernel},
    "EngramGateConvBwdOp": {"engram_gate_conv_bwd": EngramGateConvBwdKernel},
    "EngramDecodeFwdOp": {"engram_decode": EngramDecodeKernel},
    "NGramHashFwdOp": {"ngram_hash": MusaNGramHashKernel},
}
