"""The float rows of functions of `krn.math` written for the integers that have a meaning for a float too.

The average of 2 values and a sum or a difference held inside the type are integer functions first: an integer
overflows or wraps, and these say what happens instead. A float has the same question at the top of its range, where a
sum becomes an infinity. `krn.math` registers each row on its function for every float type.
"""

from .. import math
from ..types.numbers.floating import fp


def mean[F: fp](a: F, b: F) -> F:
    """(a + b) / 2, rounded once.

    2 values below 1 are summed and the sum is halved, which is exact down to the smallest float. Any other pair is
    halved first, so the sum of 2 values near the largest float does not overflow, and the half of a value that small
    beside one of 1 or more cannot move the rounding."""
    small = math.abs(a) < 1.0 and math.abs(b) < 1.0
    return (a + b) * 0.5 if small else a * 0.5 + b * 0.5


def held_sum[F: fp](a: F, b: F) -> F:
    """a + b held at the largest finite value where 2 finite operands overflow.

    The held value keeps the sign of the sum. An infinite operand and a NaN give what the sum gives."""
    total = a + b
    top = math.nextafter(a.dtype(math.inf), a.dtype(0.0))
    finite = a - a == 0.0 and b - b == 0.0
    return math.where(finite and total > top, top, math.where(finite and total < -top, -top, total))


def held_difference[F: fp](a: F, b: F) -> F:
    """a - b held at the largest finite value of the type, with its sign, as `held_sum` holds a sum."""
    return math.saturating_add(a, -b)
