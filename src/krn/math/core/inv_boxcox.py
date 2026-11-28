from ._base import Binary, fp, math, operation
from ._log1p_over import _log1p_over


@Binary
@operation
def inv_boxcox[F: fp](y: F, lmbda: F) -> F:
    """The inverse Box-Cox transform, (lmbda * y + 1)**(1 / lmbda), and exp(y) at a zero lmbda; NaN where the base is
    negative (scipy inv_boxcox).

    Approximate, measured on apple_m4 over a dense grid of float32 pairs: 250 ulp, the worst where the float32 log of
    the base, divided by lmbda, is large; its error is that of the log, scaled by 1 / lmbda.
    """
    return math.exp(y) if lmbda == 0.0 else math.exp(_log1p_over(lmbda, y))
