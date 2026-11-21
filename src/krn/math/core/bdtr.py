"""Cumulative distribution functions of scipy.special: the binomial, chi-square, F, gamma, negative binomial, Poisson
and Student t distributions, and their complements. Each composes the regularized incomplete gamma and beta functions
of `krn.math` (gammainc, gammaincc, betainc, betaincc) in plain krn code, and keeps scipy's special cases."""

from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def bdtr[F: fp](k: F, n: F, p: F) -> F:
    """The binomial cumulative distribution: the probability of at most k successes in n trials of probability p, with
    k floored; NaN below k = 0, above n and for p outside [0, 1] (scipy bdtr), and one at k = n."""
    kf = math.floor(k)
    value = math.where(kf >= n, 1.0, math.betaincc(kf + 1.0, n - kf, p))
    return math.where((kf < 0.0) or (kf > n) or (p < 0.0) or (p > 1.0), math.nan, value)
