from ..half_directed import _is_finite
from ._base import fp, kernel, math, u16


@kernel
def _half_log_edges[H: fp](x: H, finite: H) -> H:
    """`finite` for a finite x above zero, and what a logarithm is elsewhere: minus infinity at a zero, x itself at
    plus infinity and at a NaN without a sign, and a NaN below zero."""
    word = math.bitcast(x, u16)
    nothing = (word & 0x7FFF) == 0
    outside = math.where(nothing, -math.inf, math.where(word < 0x8000, x, math.nan))
    return finite if word < 0x8000 and not nothing and _is_finite(x) else outside
