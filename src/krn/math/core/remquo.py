from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from .partial_remainder import partial_remainder


@operation
def remquo[F: fp](x: F, y: F) -> tuple[F, i32]:
    """The IEEE remainder of x by y, with the quotient's sign (that of x / y) and its last three bits, as C's remquo.
    The quotient is 0 where the remainder is NaN. Exact."""
    m, low = partial_remainder(math.abs(x), math.abs(y))
    half = math.abs(y) - m
    up = m > half
    odd_tie = (m == half) and ((low & 1) == 1)
    round_up = up or odd_tie
    value = math.copysign(math.where(round_up, half, m), math.where(round_up, -x, x))
    count = (low + math.where(round_up, low * 0 + 1, low * 0)) & 7
    negative = math.copysign(1.0, x) * math.copysign(1.0, y) < 0.0
    quotient = math.where(negative, low * 0 - count, count)
    invalid = (y == 0.0) or math.isinf(x) or math.isnan(x) or math.isnan(y)
    return math.where(invalid, math.nan, value), math.where(invalid, low * 0, quotient)
