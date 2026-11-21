from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .gammaln import gammaln


@operation
def binom[F: fp](n: F, k: F) -> F:
    """The binomial coefficient C(n, k) = gamma(n + 1) / (gamma(k + 1) gamma(n - k + 1)) for n >= 0 and an integer k:
    zero when k is negative or greater than n, and NaN for any other argument. Exp of gammaln differences."""
    value = math.exp(gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0))
    outside = (k < 0.0) or (k > n)
    return math.where((n >= 0.0) and (k == math.floor(k)), math.where(outside, n * 0.0, value), math.nan)
