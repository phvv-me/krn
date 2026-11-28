from ._base import Binary, fp, math, operation
from ._log1p_over import _log1p_over


@Binary
@operation
def inv_boxcox1p[F: fp](y: F, lmbda: F) -> F:
    """The inverse Box-Cox transform shifted by one, (1 + lmbda * y)**(1 / lmbda) - 1, and expm1(y) at a zero lmbda; NaN
    where the base is negative (scipy inv_boxcox1p)."""
    return math.expm1(y) if lmbda == 0.0 else math.expm1(_log1p_over(lmbda, y))
