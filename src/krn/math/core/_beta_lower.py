from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._beta_stirling import _beta_stirling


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
