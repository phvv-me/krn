from ..._internals.forms import Modulus
from ._base import fp, math, operation


@Modulus
@operation
def angle[F: fp](x: F) -> F:
    """The angle of x from the positive real axis, in radians in (-pi, pi]."""
    return math.atan2(x.dtype(0.0), x)
