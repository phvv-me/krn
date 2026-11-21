from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _jacobi_next[F: fp](m: F, alpha: F, beta: F, x: F, current: F, previous: F) -> F:
    """The standard three-term recurrence for P_m^(alpha, beta), from P_(m-1) = current and P_(m-2) = previous."""
    s = 2.0 * m + alpha + beta
    return (
        (s - 1.0) * (s * (s - 2.0) * x + alpha * alpha - beta * beta) * current
        - 2.0 * (m + alpha - 1.0) * (m + beta - 1.0) * s * previous
    ) / (2.0 * m * (m + alpha + beta) * (s - 2.0))
