from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .partial_remainder import partial_remainder


@operation
def remainder[F: fp](x: F, y: F) -> F:
    """The IEEE remainder of x by y: x - n y for the integer n nearest to x / y, ties to the even n. The result has the
    sign of x and magnitude at most |y| / 2. A zero y, an infinite x or a NaN gives NaN; an infinite y gives x.
    Exact."""
    m, low = partial_remainder(math.abs(x), math.abs(y))
    half = math.abs(y) - m
    up = m > half
    odd_tie = (m == half) and ((low & 1) == 1)
    round_up = up or odd_tie
    value = math.copysign(math.where(round_up, half, m), math.where(round_up, -x, x))
    invalid = (y == 0.0) or math.isinf(x) or math.isnan(x) or math.isnan(y)
    return math.where(invalid, math.nan, value)
