from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def stdtr[F: fp](df: F, t: F) -> F:
    """The Student t cumulative distribution with df degrees of freedom at t, through the incomplete beta of
    df / (df + t**2), and NaN for a non-positive df (scipy stdtr)."""
    p = 0.5 * math.betainc(df * 0.5, df * 0.0 + 0.5, df / (df + t * t))
    return math.where(df <= 0.0, math.nan, math.where(t > 0.0, 1.0 - p, p))
