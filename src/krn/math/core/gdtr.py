from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def gdtr[F: fp](a: F, b: F, x: F) -> F:
    """The gamma cumulative distribution with rate a and shape b at x: the incomplete gamma of shape b at a x, and NaN
    for a negative x (scipy gdtr)."""
    return math.where(x < 0.0, math.nan, math.gammainc(b, a * x))
