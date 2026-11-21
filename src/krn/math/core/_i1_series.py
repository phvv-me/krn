from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _i1_series[F: fp](x: F) -> F:
    """I1(x) = (x / 2) sum of (x**2/4)**k / (k! (k+1)!) over k, for 0 at most x at most 8, where every term is
    positive; 30 terms are below the last bit of double at 8. The square's rounding is corrected as in _i0_series, with
    the derivative's terms divided by k + 1."""
    square = x * x
    residual = math.fma(x, x, -square) * 0.25
    quarter = square * 0.25
    term = x * 0.5
    total = term
    slope = x * 0.0
    for k in range(1, 30):
        slope = slope + term / (k + 1)
        term = term * (quarter / (k * (k + 1)))
        total = total + term
    return total + residual * slope
