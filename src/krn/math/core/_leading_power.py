from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp


@operation
def _leading_power[F: fp](n: i32 | int, x: F) -> F:
    """The infinity of x**n at an infinite x: +inf for an even n, and x itself for an odd n."""
    return math.where(n % 2 == 0, x * x * 1.0, x * 1.0)
