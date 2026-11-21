from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._zero_like import _zero_like


@operation
def _gegenbauer[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """C_n^(alpha)(x), the Gegenbauer polynomial: C_0 = 1, C_1 = 2 alpha x,
    (k+1) C_(k+1) = 2 (k + alpha) x C_k - (k + 2 alpha - 1) C_(k-1)."""
    zero = _zero_like(x)
    one = zero + 1.0
    previous = one
    current = 2.0 * alpha * x
    index = one
    for _ in range(n - 1):
        following = (2.0 * (index + alpha) * x * current - (index + 2.0 * alpha - 1.0) * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    return math.where(n < 0, zero, math.where(n == 0, one, current))


@operation
def gegenbauer[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The Gegenbauer polynomial C_n^(alpha)(x); scipy's eval_gegenbauer(n, alpha, x)."""
    return _gegenbauer(n, alpha, x)
