from ... import math
from ...types.numbers.floating import fp
from .partial_remainder import partial_remainder


def truncated[F: fp](x: F, y: F) -> F:
    """The remainder of x by y with the quotient rounded toward zero, as C's fmod: the reduced |x| with the sign of x.
    A zero y, an infinite x or a NaN gives NaN; an infinite y gives x. Exact, and the form of a type whose target has
    no instruction for it."""
    reduced, _ = partial_remainder(math.abs(x), math.abs(y))
    invalid = (y == 0.0) or math.isinf(x) or math.isnan(x) or math.isnan(y)
    return math.where(invalid, math.nan, math.copysign(reduced, x))
