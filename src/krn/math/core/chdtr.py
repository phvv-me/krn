from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def chdtr[F: fp](v: F, x: F) -> F:
    """The chi-square cumulative distribution with v degrees of freedom: the gamma CDF of shape v/2 at x/2, and NaN for
    a negative x (scipy chdtr)."""
    return math.where(x < 0.0, math.nan, math.gammainc(v * 0.5, x * 0.5))
