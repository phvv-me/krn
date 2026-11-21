from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._leading_power import _leading_power
from ._past import _past
from ._zero_like import _zero_like


@operation
def _legendre[F: fp](n: i32 | int, x: F) -> F:
    """P_n(x), the Legendre polynomial: P_0 = 1, P_1 = x, (k+1) P_(k+1) = (2k + 1) x P_k - k P_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = x
    index = one
    for _ in range(n - 1):
        following = ((2.0 * index + 1.0) * x * current - index * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), _past(infinite, current))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))
