from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _divergence_series[F: fp](t: F) -> F:
    """Sum of (-t)**j / ((j + 2) * (j + 1)) for j below 100, so that (1 + t) * log1p(t) - t is t**2 times it: at
    |t| = 3/4 the last term is 6e-17 of the first."""
    power = t * 0.0 + 1.0
    total = t * 0.0
    for j in range(100):
        total = total + power / ((j + 2) * (j + 1))
        power = power * -t
    return total


@Binary
@operation
def kl_div[F: fp](x: F, y: F) -> F:
    """x * log(x / y) - x + y for positive x and y, computed as y * t**2 * S(t) with t = (x - y) / y while |t| is below
    3/4, so the difference of nearby terms does not cancel; y for x zero and y not below zero; infinity when x or y is
    below zero, or x is positive and y is zero; NaN when either is NaN (scipy kl_div).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 12 ulp, the worst just past the series radius,
    where the two terms of the far form cancel by about a factor of four.
    """
    t = (x - y) / y
    near = y * t * t * _divergence_series(t)
    ratio = x / y
    far = x * math.where(ratio > 1e-30 and ratio < 1e30, math.log(ratio), math.log(x) - math.log(y)) - x + y
    return math.where(
        math.isnan(x) or math.isnan(y),
        math.nan,
        math.where(
            x < 0.0 or y < 0.0,
            math.inf,
            math.where(x == 0.0, y, math.where(y == 0.0, math.inf, math.where(math.abs(x - y) < 0.75 * y, near, far))),
        ),
    )
