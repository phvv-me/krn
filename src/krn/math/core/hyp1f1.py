from ._base import fp, math, operation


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
    """The confluent hypergeometric function 1F1(a; b; x), for b that is not a non-positive integer."""
    positive = _series_1f1(a, b, x * 0.0 - x if x < 0.0 else x)
    negative = math.exp(x) * _series_1f1(b - a, b, x * 0.0 - x if x < 0.0 else x)
    constant = (b == 0.0) and ((a == 0.0) or (x == 0.0))
    return math.where(constant, 1.0, negative if x < 0.0 else positive)
