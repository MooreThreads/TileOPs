import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.sampling.chain_speculative_sampling import (
    ChainSpeculativeSamplingFwdKernel as _ChainSpeculativeSamplingFwdKernel,
)
from tileops._kernels.sampling.top_k_top_p_mask import (
    TopKTopPMaskFwdKernel as _TopKTopPMaskFwdKernel,
)
from tileops.musa.kernels.sampling._base import MusaSamplingKernel
from tileops.musa.kernels.sampling.min_p_mask import MinPMaskFwdKernel
from tileops.musa.kernels.sampling.sampling_from_probs import SamplingFromProbsFwdKernel
from tileops.musa.kernels.sampling.top_k_mask import TopKMaskFwdKernel as _TopKMaskFwdKernel
from tileops.musa.kernels.sampling.top_k_mask import _top_k_mask_kernel
from tileops.musa.kernels.sampling.top_k_mask_split import (
    BINS,
    THREADS,
    TILE,
    radix_choose,
    radix_count,
    radix_mask,
)
from tileops.musa.kernels.sampling.top_p_mask import TopPMaskFwdKernel


class ChainSpeculativeSamplingFwdKernel(MusaSamplingKernel, _ChainSpeculativeSamplingFwdKernel):
    general = False
    preferred_over = frozenset({"chain_speculative_sampling"})

    @classmethod
    def _plan(cls, vocab: int, batch: int, sm_count: int) -> tuple[int, int, int, int]:
        """Use one CTA per row because TileLang MUSA cannot lower the split-row barrier."""
        vec, threads, _, _ = super()._plan(vocab, batch, sm_count)
        row_tiles = -(-(vocab // vec) // threads)
        return vec, threads, 1, row_tiles * (threads // WARP_LANES)


class TopKMaskFwdKernel(MusaSamplingKernel, _TopKMaskFwdKernel):
    general = False
    preferred_over = frozenset({"top_k_mask_fwd"})

    def __init__(self, call, config=None):
        super().__init__(call, config)
        vec = VECTOR_ACCESS_BYTES // call.dtype.itemsize
        slots = -(-call.vocab // (self._THREADS * vec))
        if slots * self._THREADS * vec != call.vocab:
            self.kernel = _top_k_mask_kernel(
                call.batch, call.vocab, self.dtype_str, force_unaligned=True
            )

    def _compile_split(self, _config):
        batch, vocab = self.call.batch, self.call.vocab
        bits = self.dtype.itemsize * 8
        passes = tuple(
            (
                radix_count.compile(batch, vocab, self.dtype_str, digit),
                radix_choose.compile(batch, vocab, bits, digit),
            )
            for digit in range(bits // 8)
        )
        return passes, radix_mask.compile(batch, vocab, self.dtype_str)

    def _uses_split(self, parts):
        batch, vocab = self.call.batch, self.call.vocab
        vector = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        slots = (vocab + self._THREADS * vector - 1) // (self._THREADS * vector)
        return (
            vocab % vector == 0
            and slots >= self._MAX_SLOTS
            and batch * self._THREADS <= self.call.sm_count * THREADS
            and batch * parts >= self.call.sm_count
        )

    def forward(self, logits, k):
        batch, vocab = self.call.batch, self.call.vocab
        parts = (vocab + TILE - 1) // TILE
        if not self._uses_split(parts):
            return super().forward(logits, k)
        self._require_devices(logits=logits, k=k)
        passes, mask = self.program(self._compile_split)
        state = logits.new_empty((batch, 2), dtype=torch.uint32)
        next_state = torch.empty_like(state)
        counts = logits.new_empty((batch, parts, BINS), dtype=torch.int32)
        for count, choose in passes:
            count(logits, state, counts)
            choose(counts, k, state, next_state)
            state, next_state = next_state, state
        return mask(logits, k, state)


class TopKTopPMaskFwdKernel(MusaSamplingKernel, _TopKTopPMaskFwdKernel):
    general = False
    preferred_over = frozenset({"top_k_top_p_mask_fwd"})


REGISTRY = {
    "ChainSpeculativeSamplingFwdOp": {
        "chain_speculative_sampling": ChainSpeculativeSamplingFwdKernel,
    },
    "MinPMaskFwdOp": {
        "min_p_mask_fwd": MinPMaskFwdKernel,
    },
    "SamplingFromProbsFwdOp": {
        "sampling_from_probs": SamplingFromProbsFwdKernel,
    },
    "TopKMaskFwdOp": {
        "top_k_mask_fwd": TopKMaskFwdKernel,
    },
    "TopKTopPMaskFwdOp": {
        "top_k_top_p_mask_fwd": TopKTopPMaskFwdKernel,
    },
    "TopPMaskFwdOp": {
        "top_p_mask_fwd": TopPMaskFwdKernel,
    },
}
