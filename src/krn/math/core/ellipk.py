from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .agm import agm


@Unary
@operation
def ellipk[F: fp](m: F) -> F:
    """The complete elliptic integral of the first kind K(m), the integral of dt / sqrt(1 - m sin(t)**2) over [0, pi/2],
    for
    m < 1 by pi / (2 agm(1, sqrt(1 - m))); infinity at m = 1, and NaN above it."""
    return math.where(
        m < 1.0,
        1.5707963267948966 / agm(1.0 + m * 0.0, math.sqrt(1.0 - m)),
        math.where(m == 1.0, m * math.inf, math.nan),
    )
