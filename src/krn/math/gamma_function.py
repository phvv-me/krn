"""The gamma function of scipy.special, as plain krn code: a degree-20 Chebyshev interpolant of gamma on (1, 2] carries
the value, and the recurrence gamma(z) = (z - 1) gamma(z - 1) reduces every positive argument to that interval, while
the reflection formula gamma(x) = pi / (sin(pi x) gamma(1 - x)) covers the negative axis. The interpolant's coefficients
are fitted to scipy's gamma in float64 and written out inline, since a kernel body cannot read a module constant."""

from krn import math
from krn._internals.operation import operation
from krn.types import i32
from krn.types.numbers.floating import fp


@operation
def _gamma_on_one_to_two[F: fp](z: F) -> F:
    """gamma(z) for z in (1, 2]: the Chebyshev series in t = 2 z - 3 by Clenshaw's recurrence, with the coefficients
    written out. The series is the interpolant of gamma on [1, 2], whose truncation is 2e-15 relative in float64 and
    whose evaluation rounds in each of its twenty steps."""
    t = 2.0 * z - 3.0
    b1 = t * 0.0
    b2 = t * 0.0
    b0 = 6.618596690244021e-16 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -3.9761067749223804e-15 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 2.3433499221188112e-14 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -1.3681736713355316e-13 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 7.973342488703056e-13 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -4.64690596885515e-12 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 2.70796924942493e-11 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -1.5779413848086682e-10 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 9.193274829809463e-10 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -5.354219729247297e-09 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 3.117724956094724e-08 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -1.811967366545191e-07 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 1.0558295462000562e-06 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -6.056761904512322e-06 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 3.606925327429651e-05 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -0.00018930245298001694 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 0.0013268081812122428 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = -0.0042198353964185515 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 0.05685043681599352 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    b0 = 0.0044153813248410285 + 2.0 * t * b1 - b2
    b2, b1 = b1, b0
    return 0.9417855977954942 + t * b1 - b2


@operation
def _gamma_positive[F: fp](z: F) -> F:
    """gamma(z) for z > 0. Below 1 the argument shifts up by one and the result divides by z. Above 2 a fixed 35-step
    recurrence multiplies the factors (z - 1), (z - 2), ... down to (1, 2]. Each factor is halved as it is multiplied,
    so the running product is gamma(z) / (gamma(r) 2**m) and cannot overflow before the value does; the power of two is
    restored at the end by an exact scaling. Past 36 the value is infinite."""
    below = z < 1.0
    r = math.where(below, z + 1.0, z)
    lead = math.where(below, 1.0 / z, z * 0.0 + 1.0)
    factor = z * 0.0 + 1.0
    count = i32(0)
    for _ in range(35):
        big = r > 2.0
        factor = math.where(big, factor * (0.5 * (r - 1.0)), factor)
        count = math.where(big, count + 1, count)
        r = math.where(big, r - 1.0, r)
    value = math.ldexp(factor * lead * _gamma_on_one_to_two(r), count)
    return math.where(z > 36.0, math.exp(math.gammaln(z)), value)


@operation
def gamma[F: fp](x: F) -> F:
    """The gamma function, as scipy.special.gamma: gamma(x) for every real x. The poles at the non-positive integers
    give NaN (scipy's convention), gamma(+0) = +inf and gamma(-0) = -inf, gamma(+inf) = +inf, and NaN where x is NaN
    or -inf. Positive arguments use the interpolant and recurrence above; the negative axis uses the
    reflection formula with the nearest integer removed exactly, so the sine is accurate near every integer.
    Measured against scipy float64, in ulp of the result. float32 on apple_m4 and neon: (0, 1) 3 ulp; [1, 2] 2 ulp;
    (2, 10] 3 ulp; (10, 34.5] 6 ulp (4.6e-7 relative); the overflow edge (34.5, 36) 5 ulp; (-1, 0) 4 ulp; [-10, -1)
    20 ulp (1.3e-6 relative); [-30, -10) 45 ulp (2.9e-6 relative). Below about -33 the result is subnormal in float32
    and carries fewer digits. float64 on neon: (0, 36) 15 ulp (1.7e-15 relative); (-1, 0) 15 ulp; [-10, -1) 24 ulp
    (2.9e-15); [-30, -10) 52 ulp (5.9e-15); (36, 171) 2.3e-13 relative, where exp of gammaln is the route. The test
    bounds are these figures with margin."""
    arg = math.where(x > 0.0, x, 1.0 - x)
    positive = _gamma_positive(arg)
    nearest = math.rint(x)
    half = math.floor(nearest * 0.5)
    sign = math.where(nearest - 2.0 * half != 0.0, x * 0.0 - 1.0, x * 0.0 + 1.0)
    reflected = 3.141592653589793 / (sign * math.sinpi(x - nearest) * positive)
    result = math.where(x > 0.0, positive, reflected)
    result = math.where((x <= 0.0) and (x == math.floor(x)), math.nan, result)
    result = math.where(x == 0.0, math.copysign(x * 0.0 + math.inf, x), result)
    return math.where(x == math.inf, x, result)
