from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _series_1f1[F: fp](a: F, b: F, x: F) -> F:
    """The sum over n of (a)_n x**n / ((b)_n n!), by 300 fixed terms: the Kummer series 1F1(a; b; x), for x >= 0. Each
    term is built from ratios that stay in range, so a sum too large for the type is infinity, not NaN."""
    term = x * 0.0 + 1.0
    total = term
    index = x * 0.0
    for _ in range(300):
        term = term * (a + index) * x / (b + index) / (index + 1.0)
        total = total + term
        index = index + 1.0
    return total


@operation
def hyp1f1[F: fp](a: F, b: F, x: F) -> F:
    """The confluent hypergeometric function 1F1(a; b; x), for b that is not a non-positive integer. For x below zero
    Kummer's transformation 1F1(a; b; x) = exp(x) 1F1(b - a; b; -x) keeps the terms positive, and a value too large for
    the type is infinity. Measured on apple_m4 in
    float32 against scipy float64 over a in [0.2, 5], b in [0.5, 6], x in [-10, 10]: relative error 5.4e-5; the test
    bound is relative 1e-4 with an absolute floor of 1e-6."""
    positive = _series_1f1(a, b, math.where(x < 0.0, x * 0.0 - x, x))
    negative = math.exp(x) * _series_1f1(b - a, b, math.where(x < 0.0, x * 0.0 - x, x))
    # at b = 0 the function has a pole, except where it is one for every b: a = 0 or x = 0, which is the limit
    constant = (b == 0.0) and ((a == 0.0) or (x == 0.0))
    return math.where(constant, 1.0, math.where(x < 0.0, negative, positive))
