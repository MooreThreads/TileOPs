from tileops._kernels.attention.gated_pool_compress import GatedPoolCompressKernel


class MusaGatedPoolCompressKernel(GatedPoolCompressKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
