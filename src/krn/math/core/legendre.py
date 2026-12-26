from ._base import fp, i32, operation
from .functions import _legendre


@operation
def legendre[F: fp](n: i32 | int, x: F) -> F:
    """The Legendre polynomial P_n(x); scipy's eval_legendre(n, x)."""
    return _legendre(n, x)
