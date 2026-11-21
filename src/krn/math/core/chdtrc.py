from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def chdtrc[F: fp](v: F, x: F) -> F:
    """The chi-square survival function with v degrees of freedom, and NaN for a negative x (scipy chdtrc)."""
    return math.where(x < 0.0, math.nan, math.gammaincc(v * 0.5, x * 0.5))
