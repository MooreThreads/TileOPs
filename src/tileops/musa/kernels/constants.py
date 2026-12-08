"""Scheduling limits for MUSA devices."""

from tileops._kernels import constants as shared_limits

# The hardware limit of the first grid dimension on MP31.
MAX_GRID_X_BLOCKS = 2**31 - 1

BLOCK_SHARED_BYTES_OPT_IN = {31: 192 * 1024}
SM_RESIDENT_BLOCKS = {31: 16}


def register_scheduling_limits():
    """Expose MP31 limits to planners shared with other backends."""
    shared_limits.BLOCK_SHARED_BYTES_OPT_IN.update(BLOCK_SHARED_BYTES_OPT_IN)
    shared_limits.SM_RESIDENT_BLOCKS.update(SM_RESIDENT_BLOCKS)
