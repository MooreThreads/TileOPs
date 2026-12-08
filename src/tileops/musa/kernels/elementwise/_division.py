"""MUSA's elementwise quotient: the shared approximation, at MUSA's reciprocal cost.

The shared bodies already round a quotient to its element type with an approximate
divide plus a correction whose result is the IEEE quotient's at that width. An IEEE
``div.rn.f32`` on MUSA is a software routine costing about a hundred times one
``__fdividef``, so the port keeps the shared approximation rather than the exact
divide the first port used.
"""

from tileops._kernels.elementwise._division import (
    approx_fdiv,
    full_range_fdiv,
    refined_reciprocal,
)
from tileops._kernels.elementwise._division import (
    float32_quotient as _shared_float32_quotient,
)

__all__ = ["approx_fdiv", "float32_quotient", "full_range_fdiv", "refined_reciprocal"]


def float32_quotient(dtype: str, num, den):
    """``num / den`` in float32, rounded to *dtype* as the reference rounds it."""
    return _shared_float32_quotient(dtype, num, den)
