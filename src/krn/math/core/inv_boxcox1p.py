from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._log1p_over import _log1p_over


@Binary
@operation
def inv_boxcox1p[F: fp](y: F, lmbda: F) -> F:
    """The inverse Box-Cox transform shifted by one, (1 + lmbda * y)**(1 / lmbda) - 1, and expm1(y) at a zero lmbda;
    NaN where the base is negative (scipy inv_boxcox1p).

    Approximate, measured on apple_m4 over a dense grid of float32 pairs: 250 ulp, the worst where the float32 log of
    the base, divided by lmbda, is large; its error is that of the log, scaled by 1 / lmbda.
    """
    return math.where(lmbda == 0.0, math.expm1(y), math.expm1(_log1p_over(lmbda, y)))
