from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ._jy_large_nonneg import _jy_large_nonneg
from .j0 import j0
from .j1 import j1


@kernel
def _j_series_order[F: fp](x: F, order: F) -> F:
    """J(order) of x for 0 at most x at most 4 and an integer order: (x / 2)**order / order! times the series in
    -(x / 2)**2
    with the term ratio -(x**2 / 4) / (j (j + order)), 30 terms."""
    one = x * 0.0 + 1.0
    half = x * 0.5
    lead = one
    for k in range(1, 256):
        lead = math.where(order >= k, lead * half / k, lead)
    quarter = -(x * x * 0.25)
    term = lead
    total = lead
    for j in range(1, 31):
        term = term * quarter / (j * (j + order))
        total = total + term
    return total


@kernel
def _miller_j_order[F: fp](x: F, order: F) -> F:
    """J(order) of x for 4 below x at most 300 by Miller's backward recurrence from order 400, f(k-1) = (2k / x) f(k) -
    f(k+1), normalized by J0 + 2 sum of J(2j) = 1. The stored values are scaled by 2**-100 whenever they pass 1e30,
    which keeps float32 in range; the scaling multiplies numerator and denominator alike."""
    one = x * 0.0 + 1.0
    f_above = x * 0.0
    f = x * 0.0 + 1e-30
    total = x * 0.0
    value = x * 0.0
    sign = x * 0.0 - 1.0
    for j in range(399):
        k = 400 - j
        below = (2 * k) / x * f - f_above
        total = total + (1.0 + sign) * below
        value = math.where(order == k - 1, below, value)
        sign = sign * -1.0
        f_above = f
        f = below
        scale = math.where(math.abs(below) > 1e30, 7.888609052210118e-31, one)
        f = f * scale
        f_above = f_above * scale
        total = total * scale
        value = value * scale
    f0 = 2.0 / x * f - f_above
    total = total + f0
    value = math.where(order == 0.0, f0, value)
    return value / total


@Binary
@operation
def jn[F: fp](n: F, x: F) -> F:
    """The Bessel function of the first kind of an integer order n, from -255 to 255: J(-n) = (-1)**n J(n), J(-x) =
    (-1)**n J(x), zero at zero for n nonzero, NaN at infinity, and NaN for a non-integer order (scipy jn gives the real
    order there, which krn does not compute). Orders 0 and 1 are j0 and j1. The power series serves 0 at most |x| at
    most 4, Miller's backward recurrence serves up to 300, and beyond 300 the Hankel expansion with forward recurrences
    in the order serves every order up to 255 (`_jy_large_nonneg`, the route of `jv`).

    Approximate, measured on apple_m4 over the test grid of float32 values: absolute error 1.3e-7 on [0, 4], 1.0e-7 on
    (4, 30], and 2.3e-7 on (30, 300] for every order; beyond 300 the error is 3.6e-6 of the amplitude sqrt(2 / (pi x)),
    about 2e-7 absolute at x = 300 (neon, float64, agrees to 4e-15 of the amplitude against mpmath).
    """
    order = math.abs(n)
    ax = math.abs(x)
    large_j, _ = _jy_large_nonneg(order, ax)
    value = math.where(
        ax <= 4.0,
        _j_series_order(ax, order),
        math.where(ax <= 300.0, _miller_j_order(ax, order), math.where(order <= 255.5, large_j, math.nan)),
    )
    j0_value = j0(ax)
    j1_value = j1(ax)
    value = math.where(order == 0.0, j0_value, math.where(order == 1.0, j1_value, value))
    odd = order - 2.0 * math.floor(order * 0.5) == 1.0
    value = math.where(n < 0.0, math.where(odd, -value, value), value)
    value = math.where(x < 0.0, math.where(odd, -value, value), value)
    return math.where((order > 255.0) or (order != math.floor(order)), math.nan, value)
