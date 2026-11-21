from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def gdtrc[F: fp](a: F, b: F, x: F) -> F:
    """The gamma survival function with rate a and shape b at x, and NaN for a negative x (scipy gdtrc)."""
    return math.where(x < 0.0, math.nan, math.gammaincc(b, a * x))
