from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _jacobi_first[F: fp](alpha: F, beta: F, x: F) -> F:
    """P_1^(alpha, beta)(x) = (alpha + 1) + (alpha + beta + 2) (x - 1) / 2, after P_0 = 1."""
    return (alpha + 1.0) + (alpha + beta + 2.0) * (x - 1.0) * 0.5
