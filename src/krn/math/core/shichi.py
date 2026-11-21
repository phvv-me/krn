from ... import math
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._ei_tail_sum import _ei_tail_sum
from .exp1 import exp1


@kernel
def _half_ei_asymptotic[F: fp](x: F) -> F:
    """Ei(x) / 2 for x above 40, as e**(x - 88 - ln 2) times e**88 over x times the tail sum, so that half of an Ei
    that overflows float32 still fits."""
    return math.exp(x - 88.0 - 0.6931471805599453) * (1.6516362549940e38 * _ei_tail_sum(x) / x)


@kernel
def _shi_series[F: fp](x: F) -> F:
    """Shi(x) = sum of x**(2k+1) / ((2k+1) (2k+1)!) over k, for 0 at most x at most 88, where every term is positive
    and 130 terms reach float32 precision."""
    term = x
    total = x * 0.0
    for k in range(0, 130):
        total = total + term / (2 * k + 1)
        term = term * ((x * x) / ((2 * k + 2) * (2 * k + 3)))
    return total


@kernel
def _chi_series[F: fp](x: F) -> F:
    """Chi(x) = gamma + log(x) + sum of x**(2k) / (2k (2k)!) over k at least 1, for 0 < x at most 88, with positive
    terms beyond the logarithm."""
    term = x * 0.0 + 1.0
    total = x * 0.0
    for k in range(1, 130):
        term = term * ((x * x) / ((2 * k - 1) * (2 * k)))
        total = total + term / (2 * k)
    return 0.5772156649015329 + math.log(x) + total  # gamma, Euler's constant


@operation
def shichi[F: fp](x: F) -> tuple[F, F]:
    """The hyperbolic sine integral Shi and the hyperbolic cosine integral Chi, as the pair (Shi(x), Chi(x)): Shi is
    odd, Chi is even, Chi is -infinity at zero, and both are NaN at NaN (scipy shichi).

    Approximate, measured on apple_m4 over a dense grid of float32 values: 4 ulp at |x| of at least 88,
    20 ulp below 40, and 33 ulp for |x| from 40 to 88 (test bound 34),
    where the 130-term series accumulates rounding over its growing terms.
    """
    ax = math.abs(x)
    small_shi = _shi_series(ax)
    small_chi = _chi_series(ax)
    half_ei = _half_ei_asymptotic(ax)
    half_e1 = 0.5 * exp1(ax)
    shi = math.where(ax <= 88.0, small_shi, half_ei + half_e1)
    chi = math.where(ax <= 88.0, small_chi, half_ei - half_e1)
    shi = math.where(ax == math.inf, math.inf, shi)
    chi = math.where(ax == math.inf, math.inf, chi)
    return math.where(x < 0.0, -shi, shi), math.where(ax == 0.0, -math.inf, chi)
