from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ...types.numbers.integer import u16
from ..half_directed import _is_finite


@kernel
def _half_log_edges[H: fp](x: H, finite: H) -> H:
    """`finite` for a finite x above zero, and what a logarithm is elsewhere: minus infinity at a zero, x itself at
    plus infinity and at a NaN without a sign, and a NaN below zero.

    The cases are read from the bits of x, so a subnormal x is above zero on a device that would compare it as
    zero."""
    word = math.bitcast(x, u16)
    nothing = (word & 0x7FFF) == 0
    outside = math.where(nothing, -math.inf, math.where(word < 0x8000, x, math.nan))
    return math.where(word < 0x8000 and not nothing and _is_finite(x), finite, outside)
