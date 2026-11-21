from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._jacobi_first import _jacobi_first
from ._jacobi_next import _jacobi_next


@operation
def _jacobi_values[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """P_n^(alpha, beta)(x), from P_0 = 1 and P_1 by the three-term recurrence."""
    previous = x * 0.0 + 1.0
    current = _jacobi_first(alpha, beta, x)
    m = x * 0.0 + 2.0
    for _ in range(n - 1):
        following = _jacobi_next(m, alpha, beta, x, current, previous)
        previous = current
        current = following
        m = m + 1.0
    return math.where(n == 0, x * 0.0 + 1.0, current)


@operation
def _jacobi_weight[F: fp](n: i32 | int, alpha: F, beta: F, nf: F, x: F) -> F:
    """The Gauss-Jacobi weight 2**(alpha + beta + 1) Gamma(n + alpha + 1) Gamma(n + beta + 1)
    / (Gamma(n + alpha + beta + 1) n!) / ((1 - x**2) P_n'(x)**2), with
    (1 - x**2) P_n' = [n (alpha - beta - (2n + alpha + beta) x) P_n
    + 2 (n + alpha) (n + beta) P_(n-1)] / (2n + alpha + beta)."""
    p = _jacobi_values(n, alpha, beta, x)
    q = _jacobi_values(n - 1, alpha, beta, x)
    s = 2.0 * nf + alpha + beta
    numerator = nf * (alpha - beta - s * x) * p + 2.0 * (nf + alpha) * (nf + beta) * q
    prefactor = math.exp(
        (alpha + beta + 1.0) * 0.6931471805599453
        + math.gammaln(nf + alpha + 1.0)
        + math.gammaln(nf + beta + 1.0)
        - math.gammaln(nf + alpha + beta + 1.0)
        - math.gammaln(nf + 1.0)
    )
    return prefactor * s * s * (1.0 - x * x) / (numerator * numerator)
