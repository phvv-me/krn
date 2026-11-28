from ..._internals.forms import Analytic
from ._base import fp, math, operation


@Analytic
@operation
def sinc[F: fp](x: F) -> F:
    """The normalized sinc, sin(pi x) / (pi x), with the value 1 at zero (torch.special.sinc and numpy's sinc agree);
    integers other than zero give zero to the precision of sinpi."""
    return x * 0.0 + 1.0 if x == 0.0 else math.sinpi(x) / (3.141592653589793 * x)
