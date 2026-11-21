from ... import math
from ..._internals.forms import Analytic
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Analytic
@operation
def cosm1[F: fp](x: F) -> F:
    """cos(x) - 1, accurate near zero: -2 sin(x / 2)**2, so a small x keeps its digits; NaN and infinity give NaN.
    Measured on apple_m4 in float32 against scipy float64 over x in [-3, 3]: relative error 3.2e-7 (absolute 4.5e-7);
    the test bound is relative 1e-6 with an absolute floor of 1e-6."""
    s = math.sin(x * 0.5)
    return -2.0 * s * s
