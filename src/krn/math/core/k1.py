from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._k1_large_ratio import _k1_large_ratio


@kernel
def _k1_small_ratio[F: fp](a: F) -> F:
    """P(a) / Q(a) of Boost's K1 on (0, 1] (Xiaogang Zhang and John Maddock, Boost Software License 1.0; coefficients
    from boost/math/special_functions/detail/bessel_k1.hpp, double precision), with a = x**2 / 4, ascending
    coefficients."""
    p = a * 1.77231085381040811e-06 + 1.00302560256614306e-05
    p = p * a + 7.11842087490330300e-03
    p = p * a - 3.62137953440350228e-03
    q = a * -8.91196859397070326e-06 + 9.85972641934416525e-04
    q = q * a - 4.80414794429043831e-02
    q = q * a + 1.0
    return p / q


@kernel
def _k1_series_ratio[F: fp](s: F) -> F:
    """P(s) / Q(s) of Boost's K1 on (0, 1] (same source), with s = x**2: the rational that multiplies x in the
    series."""
    p = s * -2.49549522229072008e-05 - 2.70619343754051620e-03
    p = p * s - 7.80929703673074907e-02
    p = p * s - 3.07965757829206184e-01
    q = s * -1.49749618004162787e-06 + 2.64524577525962719e-04
    q = q * s - 2.36316836412163098e-02
    q = q * s + 1.0
    return p / q


@Unary
@operation
def k1[F: fp](x: F) -> F:
    """The modified Bessel function of the second kind of order 1: infinite at zero, NaN below zero, and zero at
    infinity (scipy k1). Boost.Math's double-precision rational approximations (Xiaogang Zhang and John Maddock, Boost
    Software License 1.0; the coefficients are those of Boost's bessel_k1.hpp, ported as literals): on (0, 1] a series
    with log(x) and 1 / x, beyond 1 exp(-x) / sqrt(x) times a rational in 1/x, split at 700 as for k0.

    Approximate, measured on apple_m4 over 2**22 float32 values each on [2**-10, 1] and [1, 100], 2026-11-27: 3.1 ulp
    and 4.3 ulp, the exponential alone 1.4 and 1 / sqrt(x) 1.5.
    """
    quarter = x * x * 0.25
    a = ((_k1_small_ratio(quarter) + 8.69547128677368164e-02) * quarter * quarter + quarter * 0.5 + 1.0) * x * 0.5
    small = _k1_series_ratio(x * x) * x + 1.0 / x + math.log(x) * a
    ratio = _k1_large_ratio(1.0 / x) + 1.45034217834472656
    large = math.where(
        x < 700.0,
        ratio * math.exp(-x) / math.sqrt(x),
        ratio * math.exp(-x * 0.5) / math.sqrt(x) * math.exp(-x * 0.5),
    )
    value = math.where(x <= 1.0, small, large)
    return math.where(x < 0.0, math.nan, math.where(x == 0.0, math.inf, value))
