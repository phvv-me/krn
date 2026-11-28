"""The log-gamma function and the regularized incomplete gamma and beta functions of scipy.special, as plain krn code
over the strict primitives of `krn.math`. Each keeps scipy's special cases: a domain error gives NaN, and the limits
at zero and infinity are those of the regularized functions. Each docstring states its measured error on the device."""

from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import operation
from ...facts.targets import Apple
from ...types.numbers.floating import f32, fp
from ._loggamma_one_to_two import _loggamma_one_to_two
from ._stirling_series import _stirling_series

# the approximate f32 version: SHIFTS steps up to LIMIT, then Stirling's series 1 / (12 y) - 1 / (360 y**3) + ...
SHIFTS = 8
LIMIT = 8.0
HALF_LOG_TWO_PI = 0.9189385332046727
LOG_PI = 1.1447298858494002
STIRLING = (0.08333333333333333, -0.002777777777777778, 0.0007936507936507937)


@operation
def _lgamma_from_one[F: fp](z: F) -> F:
    """log(gamma(z)) for z >= 1. Below 10, eight fixed steps move the argument into [1, 2), each step multiplying in the
    factor it passes, so log(gamma(z)) = log(gamma(t)) + log(product) with no cancellation between large terms. From 10
    up, the Stirling series at z itself carries the value, its terms accurate to double precision."""
    t = z
    product = z * 0.0 + 1.0
    for _ in range(8):
        big = t >= 2.0
        product = math.where(big, product * (t - 1.0), product)
        t = math.where(big, t - 1.0, t)
    shifted = _loggamma_one_to_two(t) + math.log(product)
    stirling = (z - 0.5) * math.log(z) - z + 0.9189385332046727 + _stirling_series(z)
    return math.where(z < 10.0, shifted, stirling)


@RealVersioned
@operation
def gammaln[F: fp](x: F) -> F:
    """log(|gamma(x)|): for x >= 1 the fit and Stirling series of _lgamma_from_one; for 0 < x < 1 the recurrence
    log(gamma(x)) = log(gamma(x + 1)) - log(x); and for x <= 0 the reflection formula, so a negative x is finite where
    gamma is. A non-positive integer gives infinity, an infinite x gives infinity, and a NaN gives NaN. Measured against
    mpmath at 40 digits on random samples: float64 on neon 3 ulp over (0, 200); float32 on apple_m4 and neon 5 ulp over
    (0, 35). Near the zeros at 1 and 2 the absolute error stays below 5e-17 in float64 and 3e-8 in float32, since the
    factors carry the zeros; the worst units lie at the negative zero of log|gamma| near -2.4, where the absolute error
    is 3e-16 in float64 and 1e-7 in float32."""
    arg = math.where(x < 0.0, 1.0 - x, math.where(x < 1.0, x + 1.0, x))
    direct = _lgamma_from_one(arg)
    sine = math.sinpi(x - math.rint(x))  # the nearest integer is removed exactly, so a pole's sine is exactly zero
    reflected = 1.1447298858494002 - math.log(math.abs(sine)) - direct
    value = math.where(x < 0.0, reflected, math.where(x < 1.0, direct - math.log(x), direct))
    value = math.where(x == -math.inf, x + x, value)  # scipy's gammaln(-inf) is -inf, although gamma(-inf) is NaN
    return math.where(x == math.inf, x, value)


@gammaln.on(Apple, method="approx")
def _(x: f32):
    """The approximate log|gamma(x)| of an f32 on an Apple GPU: SHIFTS steps up to LIMIT, then Stirling's series.

    From 1/2 up the steps multiply in the factors they pass and three Stirling terms at the shifted argument carry the
    value; below 1/2 the reflection log(pi / |sin(pi x)|) - log|gamma(1 - x)|; an infinite x gives itself."""
    z = x if x >= 0.5 else 1.0 - x
    y = z
    product = z * 0.0 + 1.0
    for _ in range(SHIFTS):
        low = y < LIMIT
        product = product * y if low else product
        y = y + 1.0 if low else y
    inverse = 1.0 / y
    series = inverse * math.polyval(inverse * inverse, STIRLING)
    direct = (y - 0.5) * math.log(y) - y + HALF_LOG_TWO_PI + series - math.log(product)
    reflected = LOG_PI - math.log(math.abs(math.sinpi(x - math.rint(x)))) - direct
    value = direct if x >= 0.5 else reflected
    return x if math.abs(x) == math.inf else value
