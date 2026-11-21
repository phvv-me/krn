from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._legendre import _legendre


@operation
def legendre_polynomial_p[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.legendre_polynomial_p: P_n(x), with torch's argument order."""
    return _legendre(n, x)
