from ... import math
from ..._internals.forms import Analytic
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Analytic
@operation
def sinc[F: fp](x: F) -> F:
    """The normalized sinc, sin(pi x) / (pi x), with the value 1 at zero (torch.special.sinc and numpy's sinc agree);
    integers other than zero give zero to the precision of sinpi. Measured on apple_m4 in float32 against numpy float64
    over x in [-3, 3]: relative error 1.9e-7; the test bound is relative 1e-6 with an absolute floor of 1e-6."""
    return math.where(x == 0.0, x * 0.0 + 1.0, math.sinpi(x) / (3.141592653589793 * x))
