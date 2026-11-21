from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._gamma_fraction import _gamma_fraction
from ._gamma_series import _gamma_series
from ._loggamma_one_to_two import _loggamma_one_to_two
from .digamma import digamma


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
