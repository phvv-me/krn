from ... import math
from ..._internals.forms import Quotient
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Quotient
@operation
def xlog1py[F: fp](x: F, y: F) -> F:
    """x * log(1 + y), and zero where x is zero unless y is NaN, so 0 * log1p(-1) is 0 (scipy xlog1py).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 4 ulp.
    """
    return math.where(x == 0.0, math.where(math.isnan(y), math.nan, 0.0), x * math.log1p(y))
