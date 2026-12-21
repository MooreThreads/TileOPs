from tileops._kernels.sequence_modeling.ngram_hash import NGramHashKernel
from tileops.musa.kernels.sequence_modeling.gated_decode import (
    MusaFusedGatedDeltaNetDecodeKernel,
    MusaGatedResidualMixKernel,
    MusaGatedResidualProjectionKernel,
    MusaMoEResidualMergeKernel,
)
from tileops.musa.kernels.sequence_modeling.hyper_connection import MusaHyperConnectionPreKernel
from tileops.musa.kernels.sequence_modeling.hyper_connection_head import (
    HyperConnectionHeadSplitKernel,
)
from tileops.musa.kernels.sequence_modeling.hyper_connection_post import (
    HyperConnectionPostVectorKernel,
)
from tileops.musa.kernels.sequence_modeling.post_pre import MusaHyperConnectionPostPreKernel


class MusaSequenceModelingKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]


class MusaHyperConnectionHeadKernel(MusaSequenceModelingKernel, HyperConnectionHeadSplitKernel):
    pass


class MusaHyperConnectionPostKernel(MusaSequenceModelingKernel, HyperConnectionPostVectorKernel):
    pass


class MusaNGramHashKernel(MusaSequenceModelingKernel, NGramHashKernel):
    pass


REGISTRY = {
    "HyperConnectionPostPreFwdOp": {"hyper_connection_post_pre": MusaHyperConnectionPostPreKernel},
    "GatedResidualMixFwdOp": {"gated_decode": MusaGatedResidualMixKernel},
    "GatedResidualProjectionFwdOp": {"gated_decode": MusaGatedResidualProjectionKernel},
    "FusedGatedDeltaNetDecodeFwdOp": {"gated_decode": MusaFusedGatedDeltaNetDecodeKernel},
    "MoEResidualMergeFwdOp": {"gated_decode": MusaMoEResidualMergeKernel},
    "HyperConnectionHeadFwdOp": {"hyper_connection_head": MusaHyperConnectionHeadKernel},
    "HyperConnectionPostFwdOp": {"hyper_connection_post": MusaHyperConnectionPostKernel},
    "HyperConnectionPreFwdOp": {"hyper_connection_pre": MusaHyperConnectionPreKernel},
    "NGramHashFwdOp": {"ngram_hash": MusaNGramHashKernel},
}
