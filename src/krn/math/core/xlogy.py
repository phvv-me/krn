from ... import math
from ..._internals.forms import Quotient
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Quotient
@operation
def xlogy[F: fp](x: F, y: F) -> F:
    """x * log(y), and zero where x is zero unless y is NaN, so 0 * log(0) is 0 and 0 * log(inf) is 0 (scipy xlogy).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 3 ulp.
    """
    return math.where(x == 0.0, math.where(math.isnan(y), math.nan, 0.0), x * math.log(y))
