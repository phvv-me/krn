from ._base import Unary, fp, math, operation


@Unary
@operation
def gammasgn[F: fp](x: F) -> F:
    """The sign of gamma(x): +1 for x > 0, and for a negative non-integer x the sign that alternates with each unit of
    floor(x)."""
    whole = math.floor(x)
    odd = math.floor(x * 0.5) * 2.0 != whole
    one = math.where(x != x, x, 1.0)
    sign = -one if odd else one
    value = one if x > 0.0 else sign
    pole = math.where(x == 0.0, math.copysign(1.0, x), math.nan)
    return pole if (x <= 0.0) and (x == whole) else value
