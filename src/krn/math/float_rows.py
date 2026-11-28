from .. import math
from ..types.numbers.floating import fp


def mean[F: fp](a: F, b: F) -> F:
    """(a + b) / 2, rounded once."""
    small = math.abs(a) < 1.0 and math.abs(b) < 1.0
    return (a + b) * 0.5 if small else a * 0.5 + b * 0.5


def held_sum[F: fp](a: F, b: F) -> F:
    """a + b held at the largest finite value where 2 finite operands overflow."""
    total = a + b
    top = math.nextafter(a.dtype(math.inf), a.dtype(0.0))
    finite = a - a == 0.0 and b - b == 0.0
    return top if finite and total > top else -top if finite and total < -top else total


def held_difference[F: fp](a: F, b: F) -> F:
    """a - b held at the largest finite value of the type, with its sign, as `held_sum` holds a sum."""
    return math.saturating_add(a, -b)
