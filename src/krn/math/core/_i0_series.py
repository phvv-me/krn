from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _i0_series[F: fp](x: F) -> F:
    """I0(x) = sum of (x**2/4)**k / (k!)**2 over k, for 0 at most x at most 8, where every term is positive; 30 terms
    are below the last bit of double at 8. Each term is the last times x**2/4 over k**2, so no intermediate exceeds the
    peak term. The square x * x rounds, which shifts x**2/4 by its exact residual; the sum adds that shift times its
    derivative, the sum over k of the term before step k divided by k."""
    square = x * x
    residual = math.fma(x, x, -square) * 0.25
    quarter = square * 0.25
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    slope = x * 0.0
    for k in range(1, 30):
        slope = slope + term / k
        term = term * (quarter / (k * k))
        total = total + term
    return total + residual * slope
