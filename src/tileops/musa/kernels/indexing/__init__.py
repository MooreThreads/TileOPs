"""MUSA implementations of the indexing interfaces."""

from tileops._kernels.indexing import MaskedScatterKernel
from tileops.musa.kernels.indexing.concat import MusaConcatKernel
from tileops.musa.kernels.indexing.embedding import MusaEmbeddingKernel

__all__ = ["MusaConcatKernel", "MusaEmbeddingKernel", "MusaMaskedScatterKernel"]


class MusaMaskedScatterKernel(MaskedScatterKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
