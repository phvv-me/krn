from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._stirling_series import _stirling_series
from .gammaln import gammaln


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
