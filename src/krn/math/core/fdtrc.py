from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def fdtrc[F: fp](dfn: F, dfd: F, x: F) -> F:
    """The F survival function with dfn and dfd degrees of freedom at x, and NaN for a negative x or a non-positive dfn
    or dfd (scipy fdtrc). Its branch on w mirrors fdtr: the complement of the beta at w, or the beta at the directly
    computed u."""
    w = 1.0 / (1.0 + dfd / (dfn * x))
    u = dfd / (dfd + dfn * x)
    value = math.where(w <= 0.5, math.betaincc(dfn * 0.5, dfd * 0.5, w), math.betainc(dfd * 0.5, dfn * 0.5, u))
    return math.where((x < 0.0) or (dfn <= 0.0) or (dfd <= 0.0), math.nan, value)
