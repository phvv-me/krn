from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._k0_large_ratio import _k0_large_ratio


@kernel
def _k0_small_ratio[F: fp](a: F) -> F:
    """P(a) / Q(a) of Boost's K0 on (0, 1] (Xiaogang Zhang and John Maddock, Boost Software License 1.0; coefficients
    from boost/math/special_functions/detail/bessel_k0.hpp, double precision), with a = x**2 / 4, ascending
    coefficients."""
    p = math.polyval(
        a,
        (
            -1.372509002685546267e-01,
            2.574916117833312855e-01,
            1.395474602146869316e-02,
            5.445476986653926759e-04,
            7.125159422136622118e-06,
        ),
    )
    q = math.polyval(
        a,
        (
            1.0,
            -5.458333438017788530e-02,
            1.291052816975251298e-03,
            -1.367653946978586591e-05,
        ),
    )
    return p / q


@kernel
def _k0_small_series[F: fp](s: F) -> F:
    """P(s) of Boost's K0 on (0, 1] (same source), with s = x**2: the series from which log(x) times a is subtracted."""
    p = math.polyval(
        s,
        (
            1.159315156584124484e-01,
            2.789828789146031732e-01,
            2.524892993216121934e-02,
            8.460350907213637784e-04,
            1.491471924309617534e-05,
            1.627106892422088488e-07,
            1.208266102392756055e-09,
            6.611686391749704310e-12,
        ),
    )
    return p


@Unary
@operation
def k0[F: fp](x: F) -> F:
    """The modified Bessel function of the second kind of order 0: infinite at zero, NaN below zero, and zero at
    infinity (scipy k0). Boost.Math's double-precision rational approximations (Xiaogang Zhang and John Maddock, Boost
    Software License 1.0; the coefficients are those of Boost's bessel_k0.hpp, ported as literals): on (0, 1] a series
    with log(x), beyond 1 exp(-x) / sqrt(x) times a rational in 1/x, split at 700 so that exp(-x) does not underflow
    early.

    Approximate, measured on apple_m4 over 2**22 float32 values each on [2**-10, 1] and [1, 100], 2026-11-27: 3.5 ulp
    and 4.7 ulp, the exponential alone 1.4 and 1 / sqrt(x) 1.5.
    """
    quarter = x * x * 0.25
    a = (_k0_small_ratio(quarter) + 1.137250900268554688) * quarter + 1.0
    small = _k0_small_series(x * x) - math.log(x) * a
    ratio = _k0_large_ratio(1.0 / x) + 1.0
    large = math.where(
        x < 700.0,
        ratio * math.exp(-x) / math.sqrt(x),
        ratio * math.exp(-x * 0.5) / math.sqrt(x) * math.exp(-x * 0.5),
    )
    value = math.where(x <= 1.0, small, large)
    return math.where(x < 0.0, math.nan, math.where(x == 0.0, math.inf, value))
