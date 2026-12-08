"""Floored-quotient tiers for MUSA, whose fast reciprocal is a fast divide.

The shared tiers open with ``T.fast_rcp``, one reciprocal instruction on CUDA. MUSA's
TileLang does not carry that intrinsic, so the same tiers are built on ``div.approx``
through ``approx_fdiv``: two ulp, and, like ``fast_rcp``, a zero reciprocal where the
true one would be subnormal. The guards below refuse exactly the quotients those two
behaviours spoil, so the analysis in the shared tiers holds unchanged.
"""

import tilelang.language as T

from tileops._kernels.elementwise._division import approx_fdiv
from tileops._kernels.elementwise._nan import bound
from tileops._kernels.elementwise.arithmetic import (
    _FAST_QUOTIENT,
    _floored_quotient,
    _lifted,
    _settle_floor,
)

__all__ = ["approx_rcp", "floored_tiers"]


def approx_rcp(den):
    """``1 / den`` within two ulp, from one fast divide."""
    return approx_fdiv(T.cast(1.0, "float32"), den)


def _approximate_floor(num, den, limit, fast_body):
    """``(fast_body(k, q), holds)`` for float32 operands; see the shared one."""
    magnitude = T.abs(den)
    in_range = T.And(
        magnitude >= T.cast(2.0**-126, "float32"), magnitude <= T.cast(2.0**126, "float32")
    )
    bounded = T.abs(num) < magnitude * T.cast(min(limit, float(1 << 20)), "float32")

    def value(q):
        return _settle_floor(num, den, T.floor(_lifted(q)), q, fast_body)

    # A select mentioning the divide compiles to a branch, as one naming ``fast_rcp`` does.
    return bound(num * approx_rcp(den), value), T.And(bounded, in_range)


def floored_tiers(num, den, dtype, limit, fast_body):
    """``fast_body(k, q)`` as ``(value, holds)`` pairs, cheapest first.

    Every dtype opens with the approximate floor: one ``div.approx`` reciprocal and one
    fma, exact below a quotient of ``2**20``. The nudged tier the shared code gives a
    16-bit dtype tops out at 2**8 or 2**11, which a random operand pair passes often
    enough that the IEEE tier below it, a software divide on MUSA, sets the row's time.
    """
    cheap = _approximate_floor(num, den, min(limit, _FAST_QUOTIENT), fast_body)
    return [cheap, _floored_quotient(num, den, limit, fast_body)]
