from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._legendre import _legendre


@operation
def legendre[F: fp](n: i32 | int, x: F) -> F:
    """The Legendre polynomial P_n(x); scipy's eval_legendre(n, x)."""
    return _legendre(n, x)
