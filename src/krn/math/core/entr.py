from ._base import Unary, fp, math, operation


@Unary
@operation
def entr[F: fp](x: F) -> F:
    """-x * log(x) for x above zero, zero at zero (either sign), -infinity below zero, and NaN for NaN (scipy entr)."""
    return -x * math.log(x) if x > 0.0 else math.where(x == 0.0, 0.0, math.where(x < 0.0, -math.inf, math.nan))
