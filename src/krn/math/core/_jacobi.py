from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._zero_like import _zero_like


@operation
def _jacobi[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """P_n^(alpha, beta)(x), the Jacobi polynomial, by the standard three-term recurrence from P_0 = 1 and
    P_1 = (alpha + 1) + (alpha + beta + 2)(x - 1) / 2."""
    zero = _zero_like(x)
    one = zero + 1.0
    previous = one
    current = (alpha + 1.0) + (alpha + beta + 2.0) * (x - 1.0) * 0.5
    index = one
    for _ in range(n - 1):
        total = 2.0 * index + alpha + beta
        leading = 2.0 * (index + 1.0) * (index + 1.0 + alpha + beta) * total
        middle = (total + 1.0) * ((total + 2.0) * total * x + alpha * alpha - beta * beta) * current
        trailing = 2.0 * (index + alpha) * (index + beta) * (total + 2.0) * previous
        following = (middle - trailing) / leading
        previous = current
        current = following
        index = index + 1.0
    return math.where(n < 0, zero, math.where(n == 0, one, current))
