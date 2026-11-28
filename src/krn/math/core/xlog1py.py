from ..._internals.forms import Quotient
from ._base import fp, math, operation


@Quotient
@operation
def xlog1py[F: fp](x: F, y: F) -> F:
    """x * log(1 + y), and zero where x is zero unless y is NaN, so 0 * log1p(-1) is 0 (scipy xlog1py)."""
    return math.where(math.isnan(y), math.nan, 0.0) if x == 0.0 else x * math.log1p(y)
