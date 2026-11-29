from ..._internals.forms import RealVersioned
from ._base import NV, Apple, f32, fp, math, operation
from ._loggamma_one_to_two import _loggamma_one_to_two
from ._stirling_series import _stirling_series

SHIFTS = 8
LIMIT = 8.0
HALF_LOG_TWO_PI = 0.9189385332046727
LOG_PI = 1.1447298858494002
STIRLING = (0.08333333333333333, -0.002777777777777778, 0.0007936507936507937)


@operation
def _lgamma_from_one[F: fp](z: F) -> F:
    """log(gamma(z)) for z >= 1. Below 10, eight fixed steps move the argument into [1, 2), each step multiplying in the
    factor it passes, so log(gamma(z)) = log(gamma(t)) + log(product) with no cancellation between large terms."""
    t = z
    product = z * 0.0 + 1.0
    for _ in range(8):
        big = t >= 2.0
        product = product * (t - 1.0) if big else product
        t = t - 1.0 if big else t
    shifted = _loggamma_one_to_two(t) + math.log(product)
    stirling = (z - 0.5) * math.log(z) - z + 0.9189385332046727 + _stirling_series(z)
    return shifted if z < 10.0 else stirling


@RealVersioned
@operation
def gammaln[F: fp](x: F) -> F:
    """log(|gamma(x)|): for x >= 1 the fit and Stirling series of _lgamma_from_one; for 0 < x < 1 the recurrence
    log(gamma(x)) = log(gamma(x + 1)) - log(x); and for x <= 0 the reflection formula, so a negative x is finite where
    gamma is."""
    arg = 1.0 - x if x < 0.0 else x + 1.0 if x < 1.0 else x
    direct = _lgamma_from_one(arg)
    sine = math.sinpi(x - math.rint(x))
    reflected = 1.1447298858494002 - math.log(math.abs(sine)) - direct
    value = reflected if x < 0.0 else direct - math.log(x) if x < 1.0 else direct
    value = x + x if x == -math.inf else value
    return x if x == math.inf else value


@gammaln.on(Apple | NV, method="approx")
def _(x: f32):
    """The approximate log|gamma(x)| of an f32 on a GPU: SHIFTS steps up to LIMIT, then Stirling's series."""
    z = x if x >= 0.5 else 1.0 - x
    y = z
    product = z * 0.0 + 1.0
    for _ in range(SHIFTS):
        low = y < LIMIT
        product = product * y if low else product
        y = y + 1.0 if low else y
    inverse = 1.0 / y
    series = inverse * math.poly(inverse * inverse, STIRLING)
    direct = (y - 0.5) * math.log(y) - y + HALF_LOG_TWO_PI + series - math.log(product)
    reflected = LOG_PI - math.log(math.abs(math.sinpi(x - math.rint(x)))) - direct
    value = direct if x >= 0.5 else reflected
    return x if math.abs(x) == math.inf else value
