from ._base import Binary, fp, math, operation
from ._log1p_over import _log1p_over


@Binary
@operation
def inv_boxcox[F: fp](y: F, lmbda: F) -> F:
    """The inverse Box-Cox transform, (lmbda * y + 1)**(1 / lmbda), and exp(y) at a zero lmbda; NaN where the base is
    negative (scipy inv_boxcox)."""
    return math.exp(y) if lmbda == 0.0 else math.exp(_log1p_over(lmbda, y))
