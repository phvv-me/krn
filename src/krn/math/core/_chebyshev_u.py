from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._leading_power import _leading_power
from ._past import _past
from ._zero_like import _zero_like


@operation
def _chebyshev_u[F: fp](n: i32 | int, x: F) -> F:
    """U_n(x), the Chebyshev polynomial of the second kind: U_0 = 1, U_1 = 2 x, the recurrence of T_n."""
    one = _zero_like(x) + 1.0
    previous = one
    current = 2.0 * x
    for _ in range(n - 1):
        following = 2.0 * x * current - previous
        previous = current
        current = following
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), _past(infinite, current))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))
