"""MUSA chunk-state tiles with SQMMA-compatible shared-memory strides."""

from tileops._kernels.mamba.ssd_chunk_state import SSDChunkStateFwdKernel
from tileops.musa.kernels.mamba._base import MusaMambaKernel


class MusaSSDChunkStateFwdKernel(MusaMambaKernel, SSDChunkStateFwdKernel):
    general = False

    @property
    def default_config(self) -> dict:
        config = super().default_config
        # FP16/BF16 SQMMA cannot encode a 192-byte row from block_n=96.
        # Round the shared tile up; the original kernel zero-fills and masks its tail.
        config["block_n"] = 1 << (config["block_n"] - 1).bit_length()
        return config
