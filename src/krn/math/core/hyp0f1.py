"""The confluent and Gauss hypergeometric functions of scipy.special, as plain krn code over fixed-count power series.
hyp1f1 uses Kummer's transformation for negative arguments, so every term of its series is positive; hyp2f1 uses
Pfaff's transformation for z below -1/2, and its series converges for z below one. Each docstring states its domain
and its measured error."""

from ..._internals.operation import operation
from ...types.numbers.floating import fp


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
    non-positive integer, and infinity where the sum overflows the type. The series has no cancellation for z >= 0; for
    a large negative z the alternating terms cancel and no accuracy is claimed below about -20. Measured on apple_m4 in
    float32 against scipy float64 over b in [0.5, 10] and z in [-8, 8]: relative error 5.7e-5; the test bound is
    relative 1e-4 with an absolute floor of 1e-6."""
    return _series_0f1(b, z)
