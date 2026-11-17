"""The gamma function of scipy.special, as plain krn code: a degree-24 Chebyshev fit of gamma on [1, 2] carries the
value, the recurrence gamma(z) = (z - 1) gamma(z - 1) brings every argument below 10 into that interval, the Stirling
series with its power split carries the rest, and the reflection formula covers the negative axis. The fit's
coefficients are written out inline, since a kernel body cannot read a module constant."""

from krn import math
from krn._internals.operation import operation
from krn.math.gamma_beta import _stirling_series
from krn.types.numbers.floating import fp


@operation
def _gamma_on_one_to_two[F: fp](t: F) -> F:
    """gamma(t) for t in [1, 2]: a Chebyshev series in s = 2t - 3 by Clenshaw's recurrence, with the coefficients
    written out. The truncation after degree 24 is below 1e-18; the rounding of the 24 steps is what remains."""
    s = 2.0 * t - 3.0
    b1 = s * 0.0
    b2 = s * 0.0
    b0 = 5.987993856485306e-19 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -3.490054341717406e-18 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 2.034148542496374e-17 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -1.185584500221993e-16 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 6.910051747372101e-16 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -4.027432614949067e-15 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 2.3473194865638007e-14 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -1.368078209830916e-13 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 7.97335019200742e-13 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -4.64681865382573e-12 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 2.7079806229349544e-11 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -1.5779412802883398e-10 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 9.193275519859589e-10 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -5.354219639019687e-09 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 3.117724964715322e-08 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -1.811967365542384e-07 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 1.0558295463022833e-06 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -6.056761904460864e-06 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 3.606925327441245e-05 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -0.00018930245297988805 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 0.0013268081812124603 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = -0.00421983539641856 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 0.05685043681599363 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    b0 = 0.004415381324841007 + 2.0 * s * b1 - b2
    b2, b1 = b1, b0
    return 0.9417855977954946 + s * b1 - b2


@operation
def _gamma_below_ten[F: fp](z: F) -> F:
    """gamma(z) for 0 < z < 10: an argument below 1 moves up by one and the result divides by z; eight fixed steps then
    bring the argument into [1, 2) by the recurrence, multiplying in each factor passed, so no product exceeds 9!."""
    below = z < 1.0
    t = math.where(below, z + 1.0, z)
    scale = math.where(below, 1.0 / z, z * 0.0 + 1.0)
    product = z * 0.0 + 1.0
    for _ in range(8):
        big = t >= 2.0
        product = math.where(big, product * (t - 1.0), product)
        t = math.where(big, t - 1.0, t)
    return scale * product * _gamma_on_one_to_two(t)


@operation
def gamma[F: fp](x: F) -> F:
    """The gamma function, as scipy.special.gamma: gamma(x) for every real x. The poles at the non-positive integers
    give NaN (scipy's convention), gamma(+0) = +inf and gamma(-0) = -inf, gamma(+inf) = +inf, and NaN where x is NaN
    or -inf. Below 10 the fit and recurrence of _gamma_below_ten; from 10 up the Stirling series with the power
    pow(z, z/2 - 1/4) exp(-z/2), taken twice, so it overflows only where gamma does. The negative axis is the
    reflection gamma(x) = pi / (sin(pi x) (-x) gamma(-x)): -x is exact where 1 - x would round, and the nearest integer
    is removed from the sine exactly. Measured against mpmath at 40 digits, in ulp of the result, on random samples:
    float64 on neon (0, 171) 5 ulp, (-171, 0) 7 ulp; float32 on apple_m4 and neon (0, 35) 7 ulp, (-35, 0) 7 ulp."""
    arg = math.where(x > 0.0, x, -x)  # -x is exact, where 1 - x would round; gamma(1 - x) = -x gamma(-x)
    small = _gamma_below_ten(arg)
    capped = math.where(arg < 172.0, arg, 172.0)  # past 172 gamma overflows, so the power stops there and stays finite
    root = math.pow(capped, 0.5 * capped - 0.25) * math.exp(-0.5 * capped)
    series = 2.5066282746310002 * math.exp(_stirling_series(capped))
    large = series * root * root
    nearest = math.rint(x)
    half = math.floor(nearest * 0.5)
    sign = math.where(nearest - 2.0 * half != 0.0, x * 0.0 - 1.0, x * 0.0 + 1.0)
    numerator = 3.141592653589793 / (sign * math.sinpi(x - nearest))
    reflected_large = math.where(arg < 172.0, numerator / arg / root / (series * root), numerator * 0.0)
    reflected = math.where(arg < 10.0, numerator / (arg * small), reflected_large)
    result = math.where(x > 0.0, math.where(arg < 10.0, small, large), reflected)
    result = math.where((x <= 0.0) and (x == math.floor(x)), math.nan, result)
    result = math.where(x == 0.0, math.copysign(x * 0.0 + math.inf, x), result)
    return math.where(x == math.inf, x, result)
