from ... import math
from ..._internals.operation import operation
from ...frontend.iteration import items
from ...frontend.kernel import kernel
from ...frontend.memory import Vector, empty_like
from ...types import i32
from ...types.numbers.floating import fp
from ._laguerre_next import _laguerre_next
from ._laguerre_start import _laguerre_start
from ._sign_change import _sign_change


@operation
def _laguerre_weight[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The Gauss-Laguerre weight 1 / sum over k < n of p_k(x)**2, Christoffel's formula for the orthonormal functions;
    the weights sum to Gamma(alpha + 1)."""
    previous = x * 0.0
    current = _laguerre_start(alpha, x)
    total = x * 0.0
    k = x * 0.0
    for _ in range(n):
        total = total + current * current
        following = _laguerre_next(k, alpha, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return 1.0 / total


@operation
def _laguerre_zeros_below[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The number of zeros of L_n^(alpha) less than x, as the sign changes along p_0(x), ..., p_n(x): a Sturm sequence
    for the orthogonal polynomials, since their three-term recurrence has positive off-diagonal coefficients. Every p_k
    is positive below the zeros, so the count starts at zero."""
    previous = x * 0.0
    current = _laguerre_start(alpha, x)
    total = x * 0.0
    k = x * 0.0
    for _ in range(n):
        following = _laguerre_next(k, alpha, x, current, previous)
        total = total + _sign_change(current, following)
        previous = current
        current = following
        k = k + 1.0
    return total


@operation
def _laguerre_root[F: fp](n: i32 | int, alpha: F, nf: F, position: F) -> F:
    """The zero of L_n^(alpha) at the ascending position `position` (0 based), by bisection on the number of zeros above
    x (see _laguerre_zeros_above) on [0, 4n + 2 alpha + 2], which holds every zero: eighty halvings."""
    low = position * 0.0
    high = 4.0 * nf + 2.0 * alpha + 2.0
    for _ in range(80):
        middle = (low + high) * 0.5
        below = _laguerre_zeros_below(n, alpha, middle) <= position
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    return (low + high) * 0.5


@kernel
def _genlaguerre_nodes[F: fp](index: Vector[F], alpha: F):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _laguerre_root(n, alpha, nf, index[i])
        x_out[i] = x
        w_out[i] = _laguerre_weight(n, alpha, x)
    return x_out, w_out
