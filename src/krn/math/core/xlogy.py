from ..._internals.forms import Quotient
from ._base import fp, math, operation


@Quotient
@operation
def xlogy[F: fp](x: F, y: F) -> F:
    """x * log(y), and zero where x is zero unless y is NaN, so 0 * log(0) is 0 and 0 * log(inf) is 0 (scipy xlogy)."""
    return math.where(math.isnan(y), math.nan, 0.0) if x == 0.0 else x * math.log(y)
