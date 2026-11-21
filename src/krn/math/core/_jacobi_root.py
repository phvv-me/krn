from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._jacobi_first import _jacobi_first
from ._jacobi_next import _jacobi_next
from ._sign_change import _sign_change


@operation
def _jacobi_zeros_above[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """The number of zeros of P_n^(alpha, beta) greater than x, as the sign changes along P_0(x), ..., P_n(x): every
    P_k is positive at x = 1, so the sign changes count the zeros between x and 1 (the Sturm property)."""
    previous = x * 0.0 + 1.0
    current = _jacobi_first(alpha, beta, x)
    total = _sign_change(previous, current)
    m = x * 0.0 + 2.0
    for _ in range(n - 1):
        following = _jacobi_next(m, alpha, beta, x, current, previous)
        total = total + _sign_change(current, following)
        previous = current
        current = following
        m = m + 1.0
    return total


@operation
def _jacobi_root[F: fp](n: i32 | int, alpha: F, beta: F, nf: F, position: F) -> F:
    """The zero of P_n^(alpha, beta) at the ascending position `position` (0 based), by bisection on [-1, 1] with the
    count of zeros above x (see _jacobi_zeros_above): eighty halvings."""
    low = position * 0.0 - 1.0
    high = position * 0.0 + 1.0
    for _ in range(80):
        middle = (low + high) * 0.5
        below = _jacobi_zeros_above(n, alpha, beta, middle) >= nf - position
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    return (low + high) * 0.5
