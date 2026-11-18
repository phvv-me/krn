"""The log-gamma function and the regularized incomplete gamma and beta functions of scipy.special, as plain krn code
over the strict primitives of `krn.math`. Each keeps scipy's special cases: a domain error gives NaN, and the limits
at zero and infinity are those of the regularized functions. Each docstring states its measured error on the device."""

from krn import math
from krn._internals.forms import Binary, Unary
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.types import f32
from krn.types.numbers.floating import fp


@operation
def _loggamma_one_to_two[F: fp](t: F) -> F:
    """log(gamma(t)) for t in [1, 2]: (t - 1)(t - 2) times a Chebyshev series in s = 2t - 3, evaluated by Clenshaw's
    recurrence. The two factors carry the zeros at 1 and 2 exactly, so the value keeps its relative accuracy there; the
    series fits loggamma(t) / ((t - 1)(t - 2)), and its truncation at degree 22 is below 1e-18."""
    s = 2.0 * t - 3.0
    series = math.chebval(
        s,
        (
            0.49141539302938714,
            -0.07611416167043585,
            0.008432324965932778,
            -0.001079493726328608,
            0.00014900748003692963,
            -2.1512399888556784e-05,
            3.1979329860862186e-06,
            -4.851693012139927e-07,
            7.47148782116316e-08,
            -1.1638296700170518e-08,
            1.829400437118668e-09,
            -2.8969180607129607e-10,
            4.61570140620909e-11,
            -7.392810230497983e-12,
            1.1894280008333085e-12,
            -1.9212068676522805e-13,
            3.113975526387164e-14,
            -5.0628432984486114e-15,
            8.254150281631144e-16,
            -1.3490578987574844e-16,
            2.209876116782623e-17,
            -3.6274129549239766e-18,
            5.965430068821522e-19,
        ),
    )
    return (t - 1.0) * (t - 2.0) * series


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


@operation
def _stirling_series[F: fp](z: F) -> F:
    """The Stirling remainder c(z) of log(gamma(z)) = (z - 1/2) log z - z + log(2 pi)/2 + c(z), by its series through
    1/z**13 (the Bernoulli terms B2 to B14); for z >= 10 the next term is below 1e-16. In powers of 1/z**2 the terms
    alternate in sign, so the coefficients alternate too."""
    inverse = 1.0 / z
    squared = inverse * inverse
    return inverse * math.polyval(
        squared,
        (
            0.08333333333333333,
            -0.002777777777777778,
            0.0007936507936507937,
            -0.0005952380952380952,
            0.0008417508417508417,
            -0.0019175269175269175,
            0.0064102564102564105,
        ),
    )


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


@operation
def _stirling_error[F: fp](z: F) -> F:
    """c(z) = log(gamma(z)) - ((z - 1/2) log z - z + log(2 pi) / 2), the Stirling remainder. From 1 up it is c(z + 10)
    plus ten steps down, each step being g(w) = (w + 1/2) log(1 + 1/w) - 1 = sum over k >= 1 of u**(2k) / (2k + 1) with
    u = 1 / (2w + 1): every term is positive, so no step cancels. Below 1 it is the difference of gammaln."""
    remainder = z * 0.0
    step = z * 0.0
    for _ in range(10):
        inverse = 1.0 / (2.0 * (z + step) + 1.0)
        squared = inverse * inverse
        remainder = remainder + squared * math.polyval(
            squared,
            (
                0.3333333333333333,
                0.2,
                0.14285714285714285,
                0.1111111111111111,
                0.09090909090909091,
                0.07692307692307693,
                0.06666666666666667,
                0.058823529411764705,
                0.05263157894736842,
                0.047619047619047616,
                0.043478260869565216,
                0.04,
                0.037037037037037035,
                0.034482758620689655,
                0.03225806451612903,
                0.030303030303030304,
                0.02857142857142857,
                0.02702702702702703,
            ),
        )
        step = step + 1.0
    direct = gammaln(z) - ((z - 0.5) * math.log(z) - z + 0.9189385332046727)
    return math.where(z >= 1.0, _stirling_series(z + 10.0) + remainder, direct)


@operation
def _gamma_prefactor[F: fp](a: F, x: F) -> F:
    """x**a * exp(-x) / gamma(a), with the cancelling logarithms rearranged: with d = x - a, the exponent is
    a log1p(d / a) - d + (log a - log(2 pi)) / 2 - c(a), so the large terms a log x and x never meet."""
    offset = x - a
    near = (
        math.abs(offset) < 0.5 * a
    )  # log1p keeps the digits of d / a; far from the mode, log of x / a is exact enough
    log_term = math.where(near, a * math.log1p(offset / a), a * math.log(x / a))
    correction = 0.5 * math.log(a) - 0.9189385332046727 - _stirling_error(a) - offset  # summed before the large term
    return math.exp(log_term + correction)


@operation
def _beta_stirling_step[F: fp](y: F) -> F:
    """c(y) - c(y + 1) = (y + 1/2) log(1 + 1/y) - 1, the step of the Stirling remainder c. Above 1 it is the series
    atanh(w) / w - 1 in w = 1 / (2y + 1), whose terms are positive, so it has no cancellation; below 1 it is the
    difference itself."""
    w = 1.0 / (2.0 * y + 1.0)
    squared = w * w
    series = squared * math.polyval(
        squared,
        (
            0.3333333333333333,
            0.2,
            0.14285714285714285,
            0.1111111111111111,
            0.09090909090909091,
            0.07692307692307693,
            0.06666666666666667,
            0.058823529411764705,
            0.05263157894736842,
            0.047619047619047616,
            0.043478260869565216,
            0.04,
            0.037037037037037035,
            0.034482758620689655,
            0.03225806451612903,
            0.030303030303030304,
        ),
    )
    direct = (y + 0.5) * math.log1p(1.0 / y) - 1.0
    return math.where(y < 1.0, direct, series)


@operation
def _beta_stirling[F: fp](z: F) -> F:
    """The Stirling remainder c(z) of log(gamma(z)) = (z - 1/2) log z - z + log(2 pi) / 2 + c(z), for z > 0, to the
    rounding of its own terms: z is shifted up by one until it reaches 10, adding each step of _beta_stirling_step,
    and the asymptotic series of _stirling_series takes the rest."""
    total = z * 0.0
    y = z
    for _ in range(10):
        below = y < 10.0
        step = _beta_stirling_step(y)
        total = total + math.where(below, step, z * 0.0)
        y = math.where(below, y + 1.0, y)
    return total + _stirling_series(y)


@operation
def _beta_prefactor[F: fp](a: F, b: F, x: F) -> F:
    """x**a * (1 - x)**b / beta(a, b), with the same rearrangement: with s = a + b and d = x s - a, the exponent is
    a log1p(d / a) + b log1p(-d / b) + (log(a b / s) - log(2 pi)) / 2 + c(s) - c(a) - c(b), the Stirling remainders c
    through _beta_stirling."""
    total = a + b
    offset = x * total - a
    left = math.where(math.abs(offset) < 0.5 * a, a * math.log1p(offset / a), a * math.log(x * total / a))
    right = math.where(math.abs(offset) < 0.5 * b, b * math.log1p(-offset / b), b * math.log((1.0 - x) * total / b))
    constant = 0.5 * math.log(a * b / total) - 0.9189385332046727 + _beta_stirling(total) - _beta_stirling(a)
    exponent = left + (right + (constant - _beta_stirling(b)))  # the small terms first, so one rounding meets the large
    return math.exp(exponent)


@operation
def _gamma_series[F: fp](a: F, x: F) -> F:
    """The lower regularized gamma function by its power series, for x below a + 1, with a fixed count of 200 terms: the
    terms fall below float64 rounding after about 100 steps at a = 100 and 150 at a = 200."""
    term = 1.0 / a
    total = term
    count = a * 0.0 + 1.0  # the counter as a float of the operand's type
    for _ in range(200):
        term = term * x / (a + count)
        total = total + term
        count = count + 1.0
    return _gamma_prefactor(a, x) * total


@operation
def _gamma_fraction[F: fp](a: F, x: F) -> F:
    """The upper regularized gamma function by its continued fraction for x at or above a + 1, evaluated backward from a
    fixed depth of 60: the tail is a truncation, and the backward pass damps the rounding that the forward (modified
    Lentz) pass would accumulate over every term."""
    tail = x + 121.0 - a  # the innermost denominator x + 1 - a + 2 * 60
    index = a * 0.0 + 60.0
    for _ in range(60):
        numerator = -index * (index - a)
        tail = x + 2.0 * index - 1.0 - a + numerator / tail
        index = index - 1.0
    return _gamma_prefactor(a, x) / tail


@operation
def _gamma_log_one_plus[F: fp](a: F) -> F:
    """log(gamma(1 + a)) for 0 <= a <= 1 to the accuracy of the operand: the sum 1 + a rounds, so its exact residual
    enters through psi at the rounded sum, and the fit of _loggamma_one_to_two carries the rounded sum."""
    total = 1.0 + a
    residual = a - (total - 1.0)  # exact, since total - 1 is exact for total in [1, 2]
    return _loggamma_one_to_two(total) + residual * digamma(total)


@operation
def _gamma_small_complement[F: fp](a: F, x: F) -> F:
    """The upper regularized gamma function for 0 < a < 1 and x below a + 1, from Gamma(a, x) = Gamma(a) - gamma(a, x)
    with the terms 1 / a and x**a / a cancelled analytically: Q = -expm1(-w) - exp(-w) a T, where w = log(gamma(1 + a))
    - a log(x) and T = sum over k >= 1 of (-x)**k / (k! (a + k)). Both terms are of the order of a, so Q keeps its
    relative accuracy where it is small."""
    w = _gamma_log_one_plus(a) - a * math.log(x)
    count = a * 0.0 + 1.0
    power = a * 0.0 + 1.0
    factorial = a * 0.0 + 1.0
    total = a * 0.0
    for _ in range(30):
        power = power * (-x)
        factorial = factorial * count
        total = total + power / (factorial * (a + count))
        count = count + 1.0
    return -math.expm1(-w) - math.exp(-w) * a * total


@Binary
@operation
def gammainc[F: fp](a: F, x: F) -> F:
    """The regularized lower incomplete gamma function P(a, x) = gamma(a, x) / gamma(a), in [0, 1]: a power series below
    x = a + 1 and one minus a continued fraction above it. A non-positive a gives NaN, except that a = 0 gives 1 for
    x > 0. Measured against scipy on the table's sample: 30 units in float32 on apple_m4 and neon, and 28 in float64 on
    neon. The worst inputs have P near 1e-8 at a near 7, where the exponent a log(x / a) is about 17 and its rounding
    sets the error."""
    near = x < a + 1.0
    lower = _gamma_series(a, math.where(near, x, a + 1.0))
    upper = 1.0 - _gamma_fraction(a, math.where(near, a + 2.0, x))
    value = math.where(near, lower, upper)
    value = math.where(x == 0.0, 0.0, value)
    value = math.where(x == math.inf, 1.0, value)
    return math.where(a > 0.0, value, math.where(a == 0.0, math.where(x > 0.0, a * 0.0 + 1.0, math.nan), math.nan))


@Binary
@operation
def gammaincc[F: fp](a: F, x: F) -> F:
    """The regularized upper incomplete gamma function Q(a, x) = 1 - P(a, x), in [0, 1]: the continued fraction above
    x = a + 1, and below it the analytic bracket for a below 1 (where Q is small) or one minus the series. Domain and
    special cases as gammainc, with a = 0 giving 0 for x > 0. Measured against scipy on the table's sample: 11 units in
    float32 on apple_m4 and 8 on neon, and 20 in float64 on neon, where scipy is itself 1.5e-15 from mpmath at the worst
    input (a = 1.82, x = 2.58) and krn is 9e-16 from it."""
    near = x < a + 1.0
    below = math.where(near, x, a + 1.0)
    small = _gamma_small_complement(math.where(a < 1.0, a, a * 0.0 + 0.5), below)
    large = 1.0 - _gamma_series(a, below)
    lower = math.where(a < 1.0, small, large)
    upper = _gamma_fraction(a, math.where(near, a + 2.0, x))
    value = math.where(near, lower, upper)
    value = math.where(x == 0.0, 1.0, value)
    value = math.where(x == math.inf, 0.0, value)
    return math.where(a > 0.0, value, math.where(a == 0.0, math.where(x > 0.0, a * 0.0, math.nan), math.nan))


@operation
def _beta_fraction[F: fp](a: F, b: F, x: F) -> F:
    """The continued fraction 1 / (1 + d1 / (1 + d2 / (...))) of the regularized incomplete beta function, evaluated
    backward from a fixed depth of 400 pairs of terms. Backward evaluation damps each rounding by the levels below it,
    where a forward recurrence would accumulate one rounding per term past convergence; it converges for x up to
    a / (a + b)."""
    index = a * 0.0 + 400.0
    tail = a * 0.0 + 1.0
    for _ in range(400):
        twice = 2.0 * index
        tail = 1.0 - (a + index) * (a + b + index) * x / ((a + twice) * (a + 1.0 + twice)) / tail
        tail = 1.0 + index * (b - index) * x / ((a - 1.0 + twice) * (a + twice)) / tail
        index = index - 1.0
    tail = 1.0 - (a + b) * x / (a + 1.0) / tail
    return 1.0 / tail


@operation
def _beta_lower[F: fp](a: F, b: F, x: F) -> F:
    """I_x(a, b) for x at most a / (a + b), where the continued fraction converges: the series below x = 1/2 and the
    fraction above it. Its value is a product, so it has no cancellation; the caller takes the mirror I_(1-x)(b, a)."""
    front = _beta_prefactor(a, b, x)
    total = math.where(
        x < 0.5, _beta_series(a, b, math.where(x < 0.5, x, 0.25)), _beta_fraction(a, b, math.where(x < 0.5, 0.5, x))
    )
    return front * total / a


@operation
def _beta_edge[F: fp](a: F, x: F) -> F:
    """I_x(a, b) when one shape is zero and the other positive: with a = 0 it is zero at x = 0 and one above it, and
    with b = 0 it is zero below x = 1 and one at x = 1, the values scipy gives at those edges."""
    return math.where(a == 0.0, math.where(x > 0.0, 1.0, 0.0), math.where(x < 1.0, 0.0, 1.0))


@operation
def betainc[F: fp](a: F, b: F, x: F) -> F:
    """The regularized incomplete beta function I_x(a, b), in [0, 1], for a, b >= 0 not both zero and 0 <= x <= 1; any
    other argument gives NaN. With a = 0 it is zero at x = 0 and one above, and with b = 0 it is zero below x = 1 and
    one at x = 1 (scipy's edges). Below the mean a / (a + b) it is computed directly, and above it as one minus the
    mirror I_(1-x)(b, a), so the small side is never the complement of a larger value. Measured against the study's
    reference (scipy float64): at most 16 units in float32 on apple_m4 and neon, and at most 20 units in float64 on
    neon; the worst are far tails, near e**-27 in float32, where the rounding of the exponent sets the floor."""
    near = x < a / (a + b)
    lower = _beta_lower(a, b, math.where(near, x, 0.25))
    upper = _beta_lower(b, a, math.where(near, 0.25, 1.0 - x))
    value = math.where(near, lower, 1.0 - upper)
    value = math.where((a == 0.0) or (b == 0.0), _beta_edge(a, x), value)
    return math.where(
        (a >= 0.0) and (b >= 0.0) and ((a > 0.0) or (b > 0.0)) and (x >= 0.0) and (x <= 1.0), value, math.nan
    )


@operation
def betaincc[F: fp](a: F, b: F, x: F) -> F:
    """The complementary regularized incomplete beta function 1 - I_x(a, b), in [0, 1], with the same domain and
    zero-shape edges as betainc. Below the mean it is one minus the direct value, and above it the mirror I_(1-x)(b, a)
    itself, so the upper tail keeps its relative accuracy. Measured against the study's reference (scipy float64): at
    most 32 units in float32 on apple_m4 and 19 on neon, and at most 21 units in float64 on neon; the worst are tails
    near e**-16 to e**-19, where the rounding of the exponent sets the floor."""
    near = x < a / (a + b)
    lower = 1.0 - _beta_lower(a, b, math.where(near, x, 0.25))
    upper = _beta_lower(b, a, math.where(near, 0.25, 1.0 - x))
    value = math.where(near, lower, upper)
    value = math.where((a == 0.0) or (b == 0.0), 1.0 - _beta_edge(a, x), value)
    return math.where(
        (a >= 0.0) and (b >= 0.0) and ((a > 0.0) or (b > 0.0)) and (x >= 0.0) and (x <= 1.0), value, math.nan
    )


@operation
def _gamma_invert[F: fp](a: F, y: F, lower: F) -> F:
    """The x with P(a, x) = y when `lower` is 1, or Q(a, x) = y when it is 0. The tail of the smaller of y and 1 - y is
    the one solved: 1 - y is exact from 0.5 up, and the function is flat near 1, where the large tail sits. Bisection on
    log(x) over the whole float range, from e**-745 to e**700, with a fixed count of halvings, so a root of 1e-30 is
    reached as well as one of 1e3; both functions are monotone, so the bisection never leaves the bracket. Two Newton
    steps in x then remove the resolution of log(x), which is the coarser of the two in float32."""
    small = y < 0.5
    target = math.where(small, y, 1.0 - y)
    tail = math.where(small, lower, 1.0 - lower)
    low = target * 0.0 - 745.0
    high = target * 0.0 + 700.0
    for _ in range(64):
        middle = (low + high) * 0.5
        x = math.exp(middle)
        mass = math.where(tail > 0.5, gammainc(a, x), gammaincc(a, x))
        below = math.where(tail > 0.5, mass < target, mass > target)
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    x = math.exp((low + high) * 0.5)
    for _ in range(2):
        mass = math.where(tail > 0.5, gammainc(a, x), gammaincc(a, x))
        density = math.exp((a - 1.0) * math.log(x) - x - gammaln(a))  # the derivative of P; Q has its negative
        x = math.where(x > 0.0, x - (2.0 * tail - 1.0) * (mass - target) / density, x)
    return x


@Binary
@operation
def gammaincinv[F: fp](a: F, y: F) -> F:
    """The x with P(a, x) = y, the inverse of gammainc in x, for a > 0 and 0 <= y <= 1: zero at y = 0 and infinity at
    y = 1. At a = 0 those two ends are kept, as scipy's, and any other argument gives NaN. Solved by _gamma_invert on
    the smaller of y and 1 - y. Measured against scipy float64 on the study's sample: 53 units in float64 on neon, and
    27 and 7 units in float32 on apple_m4 and neon."""
    solved = _gamma_invert(a, y, a * 0.0 + 1.0)
    value = math.where(y == 0.0, a * 0.0, math.where(y == 1.0, a * 0.0 + math.inf, solved))
    ends = (y == 0.0) or (y == 1.0)
    return math.where((a >= 0.0) and (y >= 0.0) and (y <= 1.0) and ((a > 0.0) or ends), value, math.nan)


@Binary
@operation
def gammainccinv[F: fp](a: F, y: F) -> F:
    """The x with Q(a, x) = y, the inverse of gammaincc in x, for a > 0 and 0 <= y <= 1: infinity at y = 0 and zero at
    y = 1. At a = 0 those two ends are kept, as scipy's, and any other argument gives NaN. Solved by _gamma_invert on
    the smaller of y and 1 - y. Measured against scipy float64 on the study's sample: 30 units in float64 on neon, and
    42 and 27 units in float32 on apple_m4 and neon."""
    solved = _gamma_invert(a, y, a * 0.0)
    value = math.where(y == 0.0, a * 0.0 + math.inf, math.where(y == 1.0, a * 0.0, solved))
    ends = (y == 0.0) or (y == 1.0)
    return math.where((a >= 0.0) and (y >= 0.0) and (y <= 1.0) and ((a > 0.0) or ends), value, math.nan)


@operation
def _invert_beta[F: fp](a: F, b: F, y: F, lower: F) -> F:
    """The x with I_x(a, b) = y when `lower` is 1, or betaincc(a, b, x) = y when it is 0, solved on the tail of the
    smaller of y and 1 - y as _gamma_invert. Bisection on log(x) over the whole float range, from e**-745 to 1, with a
    fixed count of halvings; then two Newton steps in x, with the density x**(a - 1) (1 - x)**(b - 1) / beta(a, b) as
    the derivative of I, clipped to [0, 1] since a root within float32 rounding of 1 can step past it."""
    small = y < 0.5
    target = math.where(small, y, 1.0 - y)
    tail = math.where(small, lower, 1.0 - lower)
    low = target * 0.0 - 745.0
    high = target * 0.0
    for _ in range(64):
        middle = (low + high) * 0.5
        x = math.exp(middle)
        mass = math.where(tail > 0.5, betainc(a, b, x), betaincc(a, b, x))
        below = math.where(tail > 0.5, mass < target, mass > target)
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    x = math.exp((low + high) * 0.5)
    for _ in range(2):
        mass = math.where(tail > 0.5, betainc(a, b, x), betaincc(a, b, x))
        density = math.exp((a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x) - betaln(a, b))
        stepped = x - (2.0 * tail - 1.0) * (mass - target) / density
        x = math.where(x > 0.0, math.clip(stepped, 0.0, 1.0), x)
    return x


@operation
def betaincinv[F: fp](a: F, b: F, y: F) -> F:
    """The x in [0, 1] with I_x(a, b) = y, the inverse of betainc in x, for a > 0, b > 0 and 0 <= y <= 1; any other
    argument gives NaN. Solved by _invert_beta on the smaller of y and 1 - y, so a root of 1e-30 keeps its relative
    accuracy. Measured against scipy float64 on the study's sample: 25 units in float64 on neon, and 34 and 23 units in
    float32 on apple_m4 and neon."""
    solved = _invert_beta(a, b, y, a * 0.0 + 1.0)
    value = math.where(y == 0.0, y * 0.0, math.where(y == 1.0, y * 0.0 + 1.0, solved))
    return math.where((a > 0.0) and (b > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)


@operation
def betainccinv[F: fp](a: F, b: F, y: F) -> F:
    """The x in [0, 1] with betaincc(a, b, x) = y, the inverse of betaincc in x, for a > 0, b > 0 and 0 <= y <= 1; any
    other argument gives NaN. Solved by _invert_beta on the smaller of y and 1 - y, as betaincinv; zero maps to one and
    one to zero. Measured against scipy float64 on the study's sample: 40 units in float64 on neon, and 44 and 43 units
    in float32 on apple_m4 and neon; at the float32 worst input, betainc's own bias sets the error."""
    solved = _invert_beta(a, b, y, a * 0.0)
    value = math.where(y == 0.0, y * 0.0 + 1.0, math.where(y == 1.0, y * 0.0, solved))
    return math.where((a > 0.0) and (b > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)


@Binary
@operation
def betaln[F: fp](a: F, b: F) -> F:
    """log(beta(a, b)) for a > 0 and b > 0, and plus infinity when one operand is zero and neither is negative, as
    scipy's; any other argument gives NaN. With s = a + b, the Stirling form (a - 1/2) log(a / s) + (b - 1/2) log(b / s)
    + (log(2 pi) - log s) / 2 + c(a) + c(b) - c(s) (see _beta_stirling) replaces the three log-gammas, so no large
    log-gamma value meets another; the log of the larger ratio is log1p of minus the smaller over s. Its error is
    absolute, a few roundings of terms of order one: on neon in float64 at most 3.3 units of the value where
    |betaln| > 0.5, and 1e-16 absolute near its zero at a = b = 1, where it is exactly 0."""
    total = a + b
    left = (a - 0.5) * math.where(b <= a, math.log1p(-b / total), math.log(a / total))
    right = (b - 0.5) * math.where(a <= b, math.log1p(-a / total), math.log(b / total))
    constant = 0.9189385332046727 - 0.5 * math.log(total)
    value = left + right + constant + (_beta_stirling(a) + _beta_stirling(b) - _beta_stirling(total))
    # beta(1, b) is 1 / b, so an operand of 1 leaves minus the log of the other, and betaln(1, 1) is an exact zero
    value = math.where(a == 1.0, 0.0 - math.log(b), math.where(b == 1.0, 0.0 - math.log(a), value))
    value = math.where((a == 0.0) or (b == 0.0), a * 0.0 + math.inf, value)
    return math.where((a >= 0.0) and (b >= 0.0), value, math.nan)


@Binary
@operation
def beta[F: fp](a: F, b: F) -> F:
    """The beta function gamma(a) * gamma(b) / gamma(a + b) for a > 0 and b > 0, as exp of betaln; a zero operand with
    the other not negative gives plus infinity, as scipy's, and any other argument gives NaN."""
    return math.exp(betaln(a, b))


@Unary
@operation
def gammasgn[F: fp](x: F) -> F:
    """The sign of gamma(x): +1 for x > 0, and for a negative non-integer x the sign that alternates with each unit of
    floor(x). At zero it is the sign of the zero, as scipy's gammasgn gives (+1 at +0); a negative integer gives NaN,
    where gamma has a pole, and so does a NaN x."""
    whole = math.floor(x)
    odd = math.floor(x * 0.5) * 2.0 != whole
    one = math.where(x != x, x, 1.0)  # a NaN x gives a NaN, and plus infinity is positive like any x above zero
    sign = math.where(odd, -one, one)
    value = math.where(x > 0.0, one, sign)
    pole = math.where(x == 0.0, math.copysign(1.0, x), math.nan)
    return math.where((x <= 0.0) and (x == whole), pole, value)


@Unary
@operation
def rgamma[F: fp](x: F) -> F:
    """The reciprocal gamma function 1 / gamma(x), with its sign: zero at each non-positive integer, and it is exp of
    minus gammaln times gammasgn everywhere else; a NaN gives NaN."""
    whole = math.floor(x)
    value = gammasgn(x) * math.exp(-gammaln(x))
    return math.where((x <= 0.0) and (x == whole), x * 0.0, value)


@operation
def _poch_log[F: fp](z: F, m: F) -> F:
    """log(gamma(z + m) / gamma(z)) for z > 0 and z + m > 0, as m log z + (z + m - 1/2) log1p(m / z) - m plus the
    Stirling remainders c(z + m) - c(z) (see _beta_stirling), so the large logarithms of gamma never meet. Where m / z
    is near minus one, log1p would keep no digits of z + m, so the ratio (z + m) / z is taken there."""
    near = math.abs(m) < 0.5 * z
    ratio = math.where(near, math.log1p(m / z), math.log((z + m) / z))
    return m * math.log(z) + (z + m - 0.5) * ratio - m + _beta_stirling(z + m) - _beta_stirling(z)


@Binary
@operation
def poch[F: fp](z: F, m: F) -> F:
    """The Pochhammer symbol gamma(z + m) / gamma(z) for z > 0 and z + m > 0, and as scipy's for z = 0 (1 at m = 0, 0
    above); any other argument gives NaN. A whole m from 0 to 16 is the product of the factors z + k, each rounded once,
    so its relative error stays below 16 eps; any other m is the exp of _poch_log, whose error grows with the size of
    the logarithm of the result."""
    product = z * 0.0 + 1.0
    for k in range(16):
        product = math.where(m > k, product * (z + k), product)
    value = math.where((m >= 0.0) and (m == math.floor(m)) and (m <= 16.0), product, math.exp(_poch_log(z, m)))
    value = math.where(z == 0.0, math.where(m == 0.0, z * 0.0 + 1.0, z * 0.0), value)
    return math.where(((z > 0.0) and (z + m > 0.0)) or ((z == 0.0) and (m >= 0.0)), value, math.nan)


@Binary
@operation
def powm1[F: fp](x: F, y: F) -> F:
    """x**y - 1, accurate when x is near one: expm1 of y * log(x), for x >= 0; any other x gives NaN. At x = 0 it is -1
    for a positive y, 0 for y = 0 and infinity for a negative y, as scipy's."""
    value = math.where(y == 0.0, x * 0.0, math.expm1(y * math.log(x)))
    return math.where(x >= 0.0, value, math.nan)


@operation
def binom[F: fp](n: F, k: F) -> F:
    """The binomial coefficient C(n, k) = gamma(n + 1) / (gamma(k + 1) gamma(n - k + 1)) for n >= 0 and an integer k:
    zero when k is negative or greater than n, and NaN for any other argument. Exp of gammaln differences."""
    value = math.exp(gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0))
    outside = (k < 0.0) or (k > n)
    return math.where((n >= 0.0) and (k == math.floor(k)), math.where(outside, n * 0.0, value), math.nan)


@operation
def multigammaln[F: fp](a: F, d: int) -> F:
    """The multivariate log-gamma function of dimension d: the sum of gammaln(a - j / 2) for j < d, plus d(d - 1) / 4
    times log(pi), for a > (d - 1) / 2 and an integer d of at most 16; any other argument gives NaN."""
    zero = math.copysign(0.0, a)  # a zero of the operand's type that stays zero at an infinite a
    dimension = zero + d  # the dimension as the operand's type
    total = zero
    shift = zero
    index = zero
    for _ in range(16):
        total = total + math.where(index < dimension, gammaln(a - shift), zero)
        shift = shift + 0.5
        index = index + 1.0
    constant = dimension * (dimension - 1.0) * 0.25 * 1.1447298858494002
    return math.where(a > (dimension - 1.0) * 0.5, total + constant, math.nan)


@operation
def agm[F: fp](a: F, b: F) -> F:
    """The arithmetic-geometric mean of a and b, for a >= 0 and b >= 0: the common limit of the means and geometric
    means, computed by ten fixed rounds of the iteration (quadratic convergence: exact to float precision for a ratio
    below 1e6); a zero operand gives zero, or NaN with an infinite partner as scipy's, and any negative operand gives
    NaN."""
    first = a
    second = b
    for _ in range(10):
        mean = (first + second) * 0.5
        root = math.sqrt(first * second)
        first = mean
        second = root
    value = math.where((a == 0.0) or (b == 0.0), a * b * 0.0, first)
    return math.where((a >= 0.0) and (b >= 0.0), value, math.nan)


@operation
def _digamma_positive[F: fp](z: F) -> F:
    """psi(z) for z > 0: recurrence steps move z up to a limit, then the asymptotic series in 1 / z through the term in
    1 / z**14. The limit is 12 in double precision, where the omitted term is below 1e-17, and 6 in single precision,
    where the omitted term is below 1e-12 and every step costs a rounding."""
    one = z * 0.0 + 1.0
    limit = math.where(math.nextafter(one, math.inf) - one < 1e-10, z * 0.0 + 12.0, z * 0.0 + 6.0)
    shift = z * 0.0
    y = z
    for _ in range(12):
        below = y < limit
        shift = shift - math.where(below, 1.0 / y, z * 0.0)
        y = math.where(below, y + 1.0, y)
    inverse = 1.0 / y
    squared = inverse * inverse
    tail = 0.021092796092796094 - squared * 0.08333333333333333
    tail = 0.007575757575757576 - squared * tail
    tail = 0.004166666666666667 - squared * tail
    tail = 0.003968253968253968 - squared * tail
    tail = 0.008333333333333333 - squared * tail
    series = 0.08333333333333333 - squared * tail
    return shift + math.log(y) - 0.5 * inverse - squared * series


@Unary
@operation
def digamma[F: fp](x: F) -> F:
    """The digamma function psi(x) = gamma'(x) / gamma(x): below 0.5 the reflection psi(1 - x) - pi / tan(pi x), with x
    first reduced to [-1/2, 1/2] so the tangent keeps its digits near a negative integer, and above it the recurrence
    with the asymptotic series. Zero gives minus infinity, a negative integer gives NaN as scipy's psi does, an infinite
    x gives infinity, and a NaN gives NaN."""
    reflected = x < 0.5
    base = _digamma_positive(math.where(reflected, 1.0 - x, x))
    value = math.where(reflected, base - 3.141592653589793 / math.tanpi(x - math.rint(x)), base)
    negative_pole = (x < 0.0) and (x == math.floor(x))
    return math.where(negative_pole, math.nan, math.where(x == math.inf, x, value))


@operation
def _zeta_shifted[F: fp](s: F, q: F) -> F:
    """Hurwitz zeta for s > 1 and q > 0 by Euler-Maclaurin: nine explicit terms, the integral and boundary terms at
    q + 9, and six Bernoulli corrections (B2 to B12)."""
    total = q * 0.0
    count = q * 0.0
    for _ in range(9):
        total = total + math.exp(-s * math.log(q + count))
        count = count + 1.0
    base = q + 9.0
    log_base = math.log(base)
    weight = math.exp(-s * log_base)
    inverse = 1.0 / base
    squared = inverse * inverse
    rising = s
    scale = weight * inverse
    tail = 0.08333333333333333 * rising * scale
    rising = rising * (s + 1.0) * (s + 2.0)
    scale = scale * squared
    tail = tail - 0.001388888888888889 * rising * scale
    rising = rising * (s + 3.0) * (s + 4.0)
    scale = scale * squared
    tail = tail + 0.0000330687830687831 * rising * scale
    rising = rising * (s + 5.0) * (s + 6.0)
    scale = scale * squared
    tail = tail - 8.267195767195767e-7 * rising * scale
    rising = rising * (s + 7.0) * (s + 8.0)
    scale = scale * squared
    tail = tail + 2.08767569878681e-8 * rising * scale
    rising = rising * (s + 9.0) * (s + 10.0)
    scale = scale * squared
    tail = tail - 5.28419e-10 * rising * scale
    return total + math.exp((1.0 - s) * log_base) / (s - 1.0) + weight * 0.5 + tail


@Binary
@operation
def zeta[F: fp](s: F, q: F) -> F:
    """The Hurwitz zeta function sum over k >= 0 of (q + k) ** -s, for s >= 1 and q >= 0. It is infinity at s = 1 and at
    q = 0 for s > 1, as scipy's; any other argument gives NaN. Euler-Maclaurin with nine terms and six Bernoulli
    corrections."""
    value = math.where((s == 1.0) or (q == 0.0), s * 0.0 + math.inf, _zeta_shifted(s, q))
    # at s = 1 the sum is infinite for every q, so a NaN q changes nothing there, as SciPy has it
    return math.where((s >= 1.0) and ((q >= 0.0) or ((s == 1.0) and (q != q))), value, math.nan)


@operation
def _zetac_upper[F: fp](s: F) -> F:
    """zeta(s) - 1 for s > 1 without cancellation: the terms k**-s for k from 2 to 10 are summed directly, and the
    Hurwitz tail from 11 is added, so no two nearly equal numbers are subtracted."""
    total = s * 0.0
    base = s * 0.0 + 2.0
    for _ in range(9):
        total = total + math.exp(-s * math.log(base))
        base = base + 1.0
    return total + _zeta_shifted(s, base)


@operation
def _zeta_reflected[F: fp](s: F) -> F:
    """zeta(s) for s < 0 by the functional equation zeta(s) = 2**s pi**(s - 1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s).
    The sine reduces s / 2 to [-1/2, 1/2] exactly, so it is exactly zero at every even negative integer. Past 1 - s = 34
    the factors are multiplied in logarithms, so the value is finite wherever it is (scipy gives -2.3e215 at -200.5)."""
    half = s * 0.5
    whole = math.rint(half)
    odd = math.floor(whole * 0.5) * 2.0 != whole
    sign = math.where(odd, -(s * 0.0 + 1.0), s * 0.0 + 1.0)
    sine = sign * math.sinpi(half - whole)
    one_minus = 1.0 - s
    log_power = s * 0.6931471805599453 + (s - 1.0) * 1.1447298858494002
    scale = math.where(
        one_minus <= 34.0, math.exp(log_power) * math.gamma(one_minus), math.exp(log_power + math.gammaln(one_minus))
    )
    return scale * sine * _zeta_shifted(one_minus, one_minus * 0.0 + 1.0)


@Unary
@operation
def zetac[F: fp](s: F) -> F:
    """The Riemann zeta function minus one, as scipy.special.zetac: zeta(s) - 1 for every real s except 1, where it is
    infinity; zero at +inf and NaN at -inf. Above 1 it is summed without cancellation (_zetac_upper), on [0, 1) it is
    the Euler-Maclaurin Hurwitz zeta at 1 minus one, and below zero the functional equation (_zeta_reflected). Measured
    against scipy float64 on the test grid, in float32 on apple_m4 and neon: relative 1.9e-6, the worst near s = -30.5;
    in float64 on neon: 2.2e-15 relative on that grid, and 1.5e-13 at s from -100 to -250, where the rounding of gammaln
    grows with |s|. In float32 the error grows with |s| toward the overflow, 1.4e-5 near s = -60 on apple_m4."""
    lower = _zeta_shifted(s, s * 0.0 + 1.0) - 1.0
    value = math.where(s > 1.0, _zetac_upper(s), math.where(s >= 0.0, lower, _zeta_reflected(s) - 1.0))
    value = math.where(s == 1.0, s * 0.0 + math.inf, value)
    return math.where(s == math.inf, 1.0 / s, value)


@Binary
@operation
def polygamma[F: fp](n: F, x: F) -> F:
    """The polygamma function psi^(n)(x) for an integer n >= 0 and x >= 0: digamma at n = 0, and otherwise
    (-1)**(n + 1) n! zeta(n + 1, x), which at x = 0 is an infinity of that sign, as scipy's. Any other argument gives
    NaN."""
    order = n + 1.0
    odd = math.floor(order * 0.5) * 2.0 != math.floor(order)
    sign = math.where(odd, -(n * 0.0 + 1.0), n * 0.0 + 1.0)
    factorial = math.exp(gammaln(n + 1.0))
    higher = sign * factorial * zeta(order, x)
    value = math.where(n == 0.0, digamma(x), higher)
    return math.where((n >= 0.0) and (n == math.floor(n)) and (x >= 0.0), value, math.nan)


@operation
def _beta_series[F: fp](a: F, b: F, x: F) -> F:
    """The series sum over n of (a + b)_n / (a + 1)_n x**n, the hypergeometric 2F1(a + b, 1; a + 1; x), for
    0 <= x < 1/2: every term is positive, so the sum has no cancellation, and 400 fixed terms reach float64 precision
    there."""
    term = x * 0.0 + 1.0
    total = term
    index = x * 0.0
    for _ in range(400):
        term = term * x * (a + b + index) / (a + 1.0 + index)
        total = total + term
        index = index + 1.0
    return total


@specialize(zeta, Target, operands=frozenset({F16}))
def _zeta_half[F: fp](s: F, q: F) -> F:
    """Half precision computed in float32 and rounded once: the Euler-Maclaurin terms overflow a half."""
    return zeta(s.to(f32), q.to(f32)).to(s.dtype)
