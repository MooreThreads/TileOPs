import tilelang

from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.moe import MoEPermuteAlignKernel as _MoEPermuteAlignKernel
from tileops._kernels.moe import MoEUnpermuteKernel as _MoEUnpermuteKernel
from tileops.musa.kernels.moe.fused_topk import FusedTopKKernel
from tileops.musa.kernels.moe.grouped_gemm import MusaMoEGroupedGEMMKernel
from tileops.musa.kernels.moe.grouped_gemm_fp8 import MusaMoEGroupedGEMMFP8Kernel
from tileops.musa.kernels.moe.grouped_gemm_mxfp4 import MusaMoEGroupedGEMMMXFP4Kernel
from tileops.musa.kernels.moe.indexed_expert_gemm import (
    IndexedExpertDownKernel as _IndexedExpertDownKernel,
)
from tileops.musa.kernels.moe.indexed_expert_gemm import (
    IndexedExpertGateUpKernel as _IndexedExpertGateUpKernel,
)
from tileops.musa.kernels.moe.indexed_expert_gemm import (
    IndexedRouteStatsKernel as _IndexedRouteStatsKernel,
)
from tileops.musa.kernels.moe.indexed_expert_gemm import (
    IndexedWeightedReduceKernel as _IndexedWeightedReduceKernel,
)
from tileops.musa.kernels.moe.pre_permute import MoEPrePermuteContiguousKernel
from tileops.musa.kernels.moe.shared_expert_mlp import SharedExpertMLPKernel
from tileops.musa.kernels.moe.unpermute import compile_unpermute


class IndexedRouteStatsKernel(_IndexedRouteStatsKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False


class _MusaIndexedRouteTiles:
    """A route's tile streams one expert's weights, so the tile picks the streams.

    A route owns at most a handful of rows, so the projection is one long read of its
    expert's weight slice per block; the block count and the outstanding loads per block
    are what the time follows. A narrower weight tile and four warps give the S5000
    enough independent loads to run at its read bandwidth, where the shared wider tile
    with two warps reached ~60 % of it. ``block_k`` is wider where the epilogue is a
    plain cast, which the sweeps measured as the faster of the two.
    """

    @property
    def default_config(self):
        plain_cast = self.route_input  # the down projection, whose epilogue is a cast
        return {
            "block_n": 64,
            "block_k": 128 if plain_cast else 64,
            "threads": 256,
            "num_stages": 1,
        }


class IndexedExpertGateUpKernel(_MusaIndexedRouteTiles, _IndexedExpertGateUpKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    disable_tma = True
    musa_passes = True

    def _compile(self, cfg):
        cfg = dict(cfg)
        cfg["num_stages"] = 1
        return super()._compile(cfg)


class IndexedExpertDownKernel(_MusaIndexedRouteTiles, _IndexedExpertDownKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    disable_tma = True
    musa_passes = True

    def _compile(self, cfg):
        cfg = dict(cfg)
        cfg["num_stages"] = 1
        return super()._compile(cfg)


class IndexedWeightedReduceKernel(_IndexedWeightedReduceKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False


class MoEGroupedGEMMKernel(MusaMoEGroupedGEMMKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False


class MoEPermuteAlignKernel(_MoEPermuteAlignKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @staticmethod
    def _compile_musa(builder, *args):
        return tilelang.compile(
            builder.get_tir(*args),
            target="musa",
            out_idx=builder.out_idx,
            pass_configs=builder.pass_configs,
            compile_flags=["-O3", "-DNDEBUG"],
        )

    def _compile_fused(self, cfg: dict):
        return self._compile_musa(self._fused_fn)

    def _compile_align(self, cfg: dict) -> tuple:
        align = CompiledProgram(self._compile_musa(self._align_fn, cfg["threads"]))
        scatter = (
            CompiledProgram(self._compile_musa(self._scatter_fn))
            if self._scatter_fn is not None
            else None
        )
        return align, scatter


class MoEUnpermuteKernel(_MoEUnpermuteKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    general = False

    def _compile(self, cfg):
        return compile_unpermute(self, cfg)


REGISTRY = {
    "MoEGroupedGEMMMXFP4FwdOp": {"grouped_gemm_mxfp4": MusaMoEGroupedGEMMMXFP4Kernel},
    "IndexedExpertMLPFwdOp": {
        "route_stats": IndexedRouteStatsKernel,
        "expert_gate_up": IndexedExpertGateUpKernel,
        "expert_down": IndexedExpertDownKernel,
        "weighted_reduce": IndexedWeightedReduceKernel,
    },
    "FusedTopKFwdOp": {"fused_topk": FusedTopKKernel},
    "MoEGroupedGEMMFwdOp": {"grouped_gemm_mma": MoEGroupedGEMMKernel},
    "MoEGroupedGEMMFP8FwdOp": {"grouped_gemm_fp8": MusaMoEGroupedGEMMFP8Kernel},
    "MoEPermuteAlignFwdOp": {"permute_align": MoEPermuteAlignKernel},
    "MoEPrePermuteFwdOp": {"pre_permute_contiguous": MoEPrePermuteContiguousKernel},
    "MoEPrePermuteWithScalesFwdOp": {"pre_permute_contiguous": MoEPrePermuteContiguousKernel},
    "MoEPostPermuteFwdOp": {"post_permute_contiguous": MoEUnpermuteKernel},
    "SharedExpertMLPFwdOp": {"shared_expert_mlp": SharedExpertMLPKernel},
}
