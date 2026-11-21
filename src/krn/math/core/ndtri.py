from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Unary
@operation
def ndtri[F: fp](p: F) -> F:
    """The inverse of ndtr: the x with Phi(x) = p, for 0 <= p <= 1; p = 0 gives minus infinity, p = 1 gives infinity,
    and any other argument gives NaN. It is -sqrt(2) erfcinv(2 p). Measured on apple_m4 in float32 against scipy
    float64: max relative error 3e-7 over p in [1e-7, 1 - 1e-7] (the test asserts 1e-6 relative, with an absolute floor
    of 1e-6)."""
    return -1.4142135623730951 * math.erfcinv(2.0 * p)
