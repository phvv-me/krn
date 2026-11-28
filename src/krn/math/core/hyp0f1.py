from ._base import fp, operation


@operation
def _series_0f1[F: fp](b: F, z: F) -> F:
    """The sum over n of z**n / ((b)_n n!), by 300 fixed terms: the confluent series 0F1(; b; z). Each term is built
    from ratios that stay in range, so a sum too large for the type is infinity, not NaN."""
    term = z * 0.0 + 1.0
    total = term
    index = z * 0.0
    for _ in range(300):
        term = term * z / (b + index) / (index + 1.0)
        total = total + term
        index = index + 1.0
    return total


@operation
def hyp0f1[F: fp](b: F, z: F) -> F:
    """The confluent hypergeometric limit function 0F1(; b; z) = sum over n of z**n / ((b)_n n!), for b that is not a
    non-positive integer, and infinity where the sum overflows the type."""
    return _series_0f1(b, z)
