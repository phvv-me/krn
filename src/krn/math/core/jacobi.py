from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._jacobi import _jacobi


@operation
def jacobi[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """The Jacobi polynomial P_n^(alpha, beta)(x); scipy's eval_jacobi(n, alpha, beta, x)."""
    return _jacobi(n, alpha, beta, x)
