from ..._internals.forms import Analytic
from ._base import fp, math, operation


@Analytic
@operation
def cosm1[F: fp](x: F) -> F:
    """cos(x) - 1, accurate near zero: -2 sin(x / 2)**2, so a small x keeps its digits; NaN and infinity give NaN."""
    s = math.sin(x * 0.5)
    return -2.0 * s * s
