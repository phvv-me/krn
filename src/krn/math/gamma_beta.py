"""The log-gamma function and the regularized incomplete gamma and beta functions of scipy.special, as plain krn code
over the strict primitives of `krn.math`. Each keeps scipy's special cases: a domain error gives NaN, and the limits
at zero and infinity are those of the regularized functions. Each docstring states its measured error on the device."""

from krn import math
from krn._internals.forms import Binary, Unary
from krn._internals.operation import operation
from krn.types.numbers.floating import fp


@operation
def _lgamma_positive[F: fp](z: F) -> F:
    """log(gamma(z)) for z >= 0.5: the Stirling series at a shifted argument of at least 10, reached by ten fixed
    recurrence steps gamma(z) = gamma(z + k) / (z (z + 1) ... (z + k - 1)). Its error is that of the series, about
    1e-14 relative in float64, with no tabulated constants."""
    product = z * 0.0 + 1.0
    shifted = z
    for _ in range(10):
        below = shifted < 10.0
        product = math.where(below, product * shifted, product)
        shifted = math.where(below, shifted + 1.0, shifted)
    stirling = (shifted - 0.5) * math.log(shifted) - shifted + 0.9189385332046727 + _stirling_series(shifted)
    return stirling - math.log(product)


@operation
def _stirling_series[F: fp](z: F) -> F:
    """The Stirling remainder c(z) of log(gamma(z)) = (z - 1/2) log z - z + log(2 pi)/2 + c(z), by its series through
    1/z**13 (the Bernoulli terms B2 to B14); for z >= 10 the next term is below 1e-16."""
    inverse = 1.0 / z
    squared = inverse * inverse
    return inverse * (
        0.08333333333333333
        - squared
        * (
            0.002777777777777778
            - squared
            * (
                0.0007936507936507937
                - squared
                * (
                    0.0005952380952380952
                    - squared
                    * (0.0008417508417508417 - squared * (0.0019175269175269175 - squared * 0.0064102564102564105))
                )
            )
        )
    )


@operation
def gammaln[F: fp](x: F) -> F:
    """log(|gamma(x)|): the Stirling series after ten recurrence steps for x >= 0.5, and the reflection formula below
    it, so a negative x is finite where gamma is. A non-positive integer gives infinity, an infinite x gives infinity,
    and a NaN gives NaN. Measured on apple_m4 in float32 against scipy float64: max absolute error 4.1e-6 relative to
    max(|gammaln|, 1) over x in [0.05, 300] (the test bound is 1e-5); in float64 on neon, 2e-14 at 0.7, 1, 2 and 3."""
    reflected = x < 0.5
    z = math.where(reflected, 1.0 - x, x)
    direct = _lgamma_positive(z)
    sine = math.sinpi(x - math.rint(x))  # the nearest integer is removed exactly, so a pole's sine is exactly zero
    value = math.where(reflected, 1.1447298858494002 - math.log(math.abs(sine)) - direct, direct)
    value = math.where(x == -math.inf, x + x, value)  # scipy's gammaln(-inf) is -inf, although gamma(-inf) is NaN
    return math.where(x == math.inf, x, value)


@operation
def _stirling_error[F: fp](z: F) -> F:
    """c(z) = log(gamma(z)) - ((z - 1/2) log z - z + log(2 pi) / 2), the Stirling remainder: its asymptotic series
    through 1/z**9 for z >= 10 (the next term is below 2e-14 there), and the difference of gammaln below 10."""
    direct = gammaln(z) - ((z - 0.5) * math.log(z) - z + 0.9189385332046727)
    return math.where(z >= 10.0, _stirling_series(z), direct)


@operation
def _gamma_prefactor[F: fp](a: F, x: F) -> F:
    """x**a * exp(-x) / gamma(a), with the cancelling logarithms rearranged: with d = x - a, the exponent is
    a log1p(d / a) - d + (log a - log(2 pi)) / 2 - c(a), so the large terms a log x and x never meet."""
    offset = x - a
    near = (
        math.abs(offset) < 0.5 * a
    )  # log1p keeps the digits of d / a; far from the mode, log of x / a is exact enough
    log_term = math.where(near, a * math.log1p(offset / a), a * math.log(x / a))
    exponent = log_term - offset + 0.5 * math.log(a) - 0.9189385332046727 - _stirling_error(a)
    return math.exp(exponent)


@operation
def _beta_prefactor[F: fp](a: F, b: F, x: F) -> F:
    """x**a * (1 - x)**b / beta(a, b), with the same rearrangement: with s = a + b and d = x s - a, the exponent is
    a log1p(d / a) + b log1p(-d / b) + (log(a b / s) - log(2 pi)) / 2 + c(s) - c(a) - c(b)."""
    total = a + b
    offset = x * total - a
    left = math.where(math.abs(offset) < 0.5 * a, a * math.log1p(offset / a), a * math.log(x * total / a))
    right = math.where(math.abs(offset) < 0.5 * b, b * math.log1p(-offset / b), b * math.log((1.0 - x) * total / b))
    exponent = (
        left
        + right
        + 0.5 * math.log(a * b / total)
        - 0.9189385332046727
        + _stirling_error(total)
        - _stirling_error(a)
        - _stirling_error(b)
    )
    return math.exp(exponent)


@operation
def _gamma_series[F: fp](a: F, x: F) -> F:
    """The lower regularized gamma function by its power series, for x below a + 1, with a fixed count of terms."""
    term = 1.0 / a
    total = term
    count = a * 0.0 + 1.0  # the counter as a float of the operand's type
    for _ in range(400):
        term = term * x / (a + count)
        total = total + term
        count = count + 1.0
    return _gamma_prefactor(a, x) * total


@operation
def _gamma_fraction[F: fp](a: F, x: F) -> F:
    """The upper regularized gamma function by its continued fraction (modified Lentz), for x above a + 1, with a fixed
    count of terms."""
    tiny = 1e-30
    b = x + 1.0 - a
    c = b * 0.0 + 1e30  # 1 / tiny, as the operand's type
    d = 1.0 / b
    h = d
    index = a * 0.0 + 1.0
    for _ in range(400):
        an = -index * (index - a)
        b = b + 2.0
        d = an * d + b
        d = math.where(math.abs(d) < tiny, tiny, d)
        c = b + an / c
        c = math.where(math.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        h = h * d * c
        index = index + 1.0
    return _gamma_prefactor(a, x) * h


@Binary
@operation
def gammainc[F: fp](a: F, x: F) -> F:
    """The regularized lower incomplete gamma function P(a, x) = gamma(a, x) / gamma(a), in [0, 1]: a power series below
    x = a + 1 and one minus a continued fraction above it. A non-positive a gives NaN, except that a = 0 gives 1 for
    x > 0. Measured on apple_m4 in float32 against scipy float64: max relative error 1.2e-5 over a in [0.1, 100], x in
    [1e-3, 300], and 1.7e-5 on the tails with a and x up to 200 (the test bound is 5e-5)."""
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
    x = a + 1 and one minus the series below it. Domain and special cases as gammainc, with a = 0 giving 0 for x > 0.
    Measured on apple_m4 in float32 against scipy float64: max relative error 4.2e-5 over the grid of gammainc, and
    2.0e-5 on the tails (the test bound is 1e-4)."""
    near = x < a + 1.0
    lower = 1.0 - _gamma_series(a, math.where(near, x, a + 1.0))
    upper = _gamma_fraction(a, math.where(near, a + 2.0, x))
    value = math.where(near, lower, upper)
    value = math.where(x == 0.0, 1.0, value)
    value = math.where(x == math.inf, 0.0, value)
    return math.where(a > 0.0, value, math.where(a == 0.0, math.where(x > 0.0, a * 0.0, math.nan), math.nan))


@operation
def _beta_fraction[F: fp](a: F, b: F, x: F) -> F:
    """The continued fraction of the regularized incomplete beta function, by the modified Lentz method, with a fixed
    count of terms; it converges for x below (a + 1) / (a + b + 2)."""
    tiny = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = a * 0.0 + 1.0
    d = 1.0 - qab * x / qap
    d = math.where(math.abs(d) < tiny, tiny, d)
    d = 1.0 / d
    h = d
    index = a * 0.0 + 1.0
    for _ in range(400):
        twice = 2.0 * index
        step = index * (b - index) * x / ((qam + twice) * (a + twice))
        d = 1.0 + step * d
        d = math.where(math.abs(d) < tiny, tiny, d)
        c = 1.0 + step / c
        c = math.where(math.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        h = h * d * c
        step = -(a + index) * (qab + index) * x / ((a + twice) * (qap + twice))
        d = 1.0 + step * d
        d = math.where(math.abs(d) < tiny, tiny, d)
        c = 1.0 + step / c
        c = math.where(math.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        h = h * d * c
        index = index + 1.0
    return h


@operation
def betainc[F: fp](a: F, b: F, x: F) -> F:
    """The regularized incomplete beta function I_x(a, b), in [0, 1], for a > 0, b > 0 and 0 <= x <= 1; any other
    argument gives NaN. It is the continued fraction below (a + 1) / (a + b + 2) and one minus the mirrored fraction
    above it, so the fraction always converges. Below x = 1/2 the direct branch is the series (no cancellation).
    Measured on apple_m4 in float32 against scipy float64: max relative error 3.2e-5 over a and b in [0.1, 100], x in
    [0, 1], and
    1.9e-5 on the small-x tail (the test bound is 1.5e-4). In float64 on neon the same grid, with a and b up to 200,
    gives 1.3e-13: the far tails, where the result is about e**-70, carry the rounding of the exponent."""
    near = x < (a + 1.0) / (a + b + 2.0)
    front = _beta_prefactor(a, b, x)
    direct_sum = math.where(
        x < 0.5, _beta_series(a, b, math.where(x < 0.5, x, 0.25)), _beta_fraction(a, b, math.where(near, x, 0.5))
    )
    direct = front * direct_sum / a
    mirrored = 1.0 - front * _beta_fraction(b, a, math.where(near, 0.5, 1.0 - x)) / b
    value = math.where(near, direct, mirrored)
    return math.where((a > 0.0) and (b > 0.0) and (x >= 0.0) and (x <= 1.0), value, math.nan)


@operation
def betaincc[F: fp](a: F, b: F, x: F) -> F:
    """The complementary regularized incomplete beta function 1 - I_x(a, b), in [0, 1], with the same domain as betainc.
    It is computed from the fraction that converges at x, so the upper tail keeps its relative accuracy. Measured on
    apple_m4 in float32 against scipy float64: max relative error 6.3e-5 over the grid of betainc, and 5.1e-5 on the
    tail near one (the test bound is 2e-4)."""
    near = x < (a + 1.0) / (a + b + 2.0)
    front = _beta_prefactor(a, b, x)
    direct_sum = math.where(
        x < 0.5, _beta_series(a, b, math.where(x < 0.5, x, 0.25)), _beta_fraction(a, b, math.where(near, x, 0.5))
    )
    direct = 1.0 - front * direct_sum / a
    mirrored = front * _beta_fraction(b, a, math.where(near, 0.5, 1.0 - x)) / b
    value = math.where(near, direct, mirrored)
    return math.where((a > 0.0) and (b > 0.0) and (x >= 0.0) and (x <= 1.0), value, math.nan)


@operation
def _gamma_invert[F: fp](a: F, y: F, lower: F) -> F:
    """The x with P(a, x) = y when `lower` is 1, or Q(a, x) = y when it is 0, by bisection on log(x) over [e**-80,
    e**88] with a fixed count of halvings; both regularized functions are monotone, so the bisection never leaves the
    bracket."""
    low = y * 0.0 - 80.0
    high = y * 0.0 + 88.0
    for _ in range(64):
        middle = (low + high) * 0.5
        x = math.exp(middle)
        mass = math.where(lower > 0.5, gammainc(a, x), gammaincc(a, x))
        below = math.where(lower > 0.5, mass < y, mass > y)
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    return math.exp((low + high) * 0.5)


@Binary
@operation
def gammaincinv[F: fp](a: F, y: F) -> F:
    """The x with P(a, x) = y, the inverse of gammainc in x, for a > 0 and 0 <= y <= 1: zero at y = 0 and infinity at
    y = 1. Any other argument gives NaN. Bisection on log(x), so its accuracy is set by the bisection count and by
    gammainc at the solution."""
    solved = _gamma_invert(a, y, a * 0.0 + 1.0)
    value = math.where(y == 0.0, a * 0.0, math.where(y == 1.0, a * 0.0 + math.inf, solved))
    return math.where((a > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)


@Binary
@operation
def gammainccinv[F: fp](a: F, y: F) -> F:
    """The x with Q(a, x) = y, the inverse of gammaincc in x, for a > 0 and 0 <= y <= 1: infinity at y = 0 and zero at
    y = 1. Any other argument gives NaN. Bisection on log(x), as gammaincinv."""
    solved = _gamma_invert(a, y, a * 0.0)
    value = math.where(y == 0.0, a * 0.0 + math.inf, math.where(y == 1.0, a * 0.0, solved))
    return math.where((a > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)


@operation
def betaincinv[F: fp](a: F, b: F, y: F) -> F:
    """The x in [0, 1] with I_x(a, b) = y, the inverse of betainc in x, for a > 0, b > 0 and 0 <= y <= 1; any other
    argument gives NaN. Bisection on [0, 1] with 64 halvings: the absolute error is below 2**-60 at any solution, and
    the relative error is that bound divided by x."""
    low = y * 0.0
    high = y * 0.0 + 1.0
    for _ in range(64):
        middle = (low + high) * 0.5
        below = betainc(a, b, middle) < y
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    solved = (low + high) * 0.5
    value = math.where(y == 0.0, y * 0.0, math.where(y == 1.0, y * 0.0 + 1.0, solved))
    return math.where((a > 0.0) and (b > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)


@operation
def betainccinv[F: fp](a: F, b: F, y: F) -> F:
    """The x in [0, 1] with betaincc(a, b, x) = y, the inverse of betaincc in x, for a > 0, b > 0 and 0 <= y <= 1; any
    other argument gives NaN. Bisection on [0, 1] with 64 halvings on betaincc itself, as betaincinv: zero maps to one
    and one to zero. Measured against scipy float64 on a, b in [0.5, 20] and y in [1e-3, 0.95]: relative 6.7e-6 in
    float32 on apple_m4 (5.1e-6 on neon), set by the float32 betaincc it inverts; 1.2e-14 in float64 on neon."""
    low = y * 0.0
    high = y * 0.0 + 1.0
    for _ in range(64):
        middle = (low + high) * 0.5
        above = betaincc(a, b, middle) > y
        low = math.where(above, middle, low)
        high = math.where(above, high, middle)
    solved = (low + high) * 0.5
    value = math.where(y == 0.0, y * 0.0 + 1.0, math.where(y == 1.0, y * 0.0, solved))
    return math.where((a > 0.0) and (b > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)


@Binary
@operation
def betaln[F: fp](a: F, b: F) -> F:
    """log(beta(a, b)) = log|gamma(a)| + log|gamma(b)| - log|gamma(a + b)| for a > 0 and b > 0; any other argument gives
    NaN. It is a difference of three gammaln values, so its error is absolute: measured on apple_m4 in float32 at most
    2e-5 over a and b in [0.1, 50] (the test bound is 2e-3 relative to max(|betaln|, 2e-2))."""
    value = gammaln(a) + gammaln(b) - gammaln(a + b)
    return math.where((a > 0.0) and (b > 0.0), value, math.nan)


@Binary
@operation
def beta[F: fp](a: F, b: F) -> F:
    """The beta function gamma(a) * gamma(b) / gamma(a + b) for a > 0 and b > 0, as exp of betaln; any other argument
    gives NaN."""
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


@Binary
@operation
def poch[F: fp](z: F, m: F) -> F:
    """The Pochhammer symbol gamma(z + m) / gamma(z) for z > 0 and z + m > 0, as exp of a difference of gammaln; any
    other argument gives NaN. Its relative error grows with |gammaln(z)| (about 1e-5 at z = 100)."""
    value = math.exp(gammaln(z + m) - gammaln(z))
    return math.where((z > 0.0) and (z + m > 0.0), value, math.nan)


@Binary
@operation
def powm1[F: fp](x: F, y: F) -> F:
    """x**y - 1, accurate when x is near one: expm1 of y * log(x), for x > 0; any other x gives NaN. Zero to the power
    of a positive y gives -1, as x**y - 1 does."""
    return math.where(x > 0.0, math.expm1(y * math.log(x)), math.nan)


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
    below 1e6); a zero operand gives zero, and any negative operand gives NaN."""
    first = a
    second = b
    for _ in range(10):
        mean = (first + second) * 0.5
        root = math.sqrt(first * second)
        first = mean
        second = root
    return math.where((a >= 0.0) and (b >= 0.0), first, math.nan)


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
    """The Hurwitz zeta function sum over k >= 0 of (q + k) ** -s, for s > 1 and q > 0. At s = 1 it is infinity; any
    other argument gives NaN. Euler-Maclaurin with nine terms and six Bernoulli corrections."""
    value = math.where(s == 1.0, s * 0.0 + math.inf, _zeta_shifted(s, q))
    return math.where((s > 1.0) and (q > 0.0), value, math.nan)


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
    """The polygamma function psi^(n)(x) for an integer n >= 0 and x > 0: digamma at n = 0, and otherwise
    (-1)**(n + 1) n! zeta(n + 1, x). Any other argument gives NaN."""
    order = n + 1.0
    odd = math.floor(order * 0.5) * 2.0 != math.floor(order)
    sign = math.where(odd, -(n * 0.0 + 1.0), n * 0.0 + 1.0)
    factorial = math.exp(gammaln(n + 1.0))
    higher = sign * factorial * zeta(order, x)
    value = math.where(n == 0.0, digamma(x), higher)
    return math.where((n >= 0.0) and (n == math.floor(n)) and (x > 0.0), value, math.nan)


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
