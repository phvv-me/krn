from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def fdtr[F: fp](dfn: F, dfd: F, x: F) -> F:
    """The F cumulative distribution with dfn and dfd degrees of freedom at x, the incomplete beta of w = dfn x /
    (dfn x + dfd), and NaN for a negative x or a non-positive dfn or dfd (scipy fdtr). Above w = 1/2 the complement is
    taken from u = 1 - w, which is computed directly, so that a small result keeps its digits."""
    w = 1.0 / (1.0 + dfd / (dfn * x))
    u = dfd / (dfd + dfn * x)
    value = math.where(w <= 0.5, math.betainc(dfn * 0.5, dfd * 0.5, w), math.betaincc(dfd * 0.5, dfn * 0.5, u))
    return math.where((x < 0.0) or (dfn <= 0.0) or (dfd <= 0.0), math.nan, value)
