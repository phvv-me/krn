from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._legendre import _legendre


@operation
def sh_legendre[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Legendre polynomial P_n(2x - 1); scipy's eval_sh_legendre(n, x)."""
    return _legendre(n, 2.0 * x - 1.0)
