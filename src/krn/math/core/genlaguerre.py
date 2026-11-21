from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._leading_power import _leading_power
from ._zero_like import _zero_like


@operation
def _genlaguerre[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """L_n^(alpha)(x), the generalized Laguerre polynomial: L_0 = 1, L_1 = 1 + alpha - x,
    (k+1) L_(k+1) = (2k + 1 + alpha - x) L_k - (k + alpha) L_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = one + alpha - x
    index = one
    for _ in range(n - 1):
        following = ((2.0 * index + 1.0 + alpha - x) * current - (index + alpha) * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    infinite = _leading_power(n, -x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), current)
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def genlaguerre[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The generalized Laguerre polynomial L_n^(alpha)(x); scipy's eval_genlaguerre(n, alpha, x)."""
    return _genlaguerre(n, alpha, x)
