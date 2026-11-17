"""Exponential and related integrals of scipy.special: E1 (exp1), Ei (expi), E_n (expn), the sine and cosine integrals
(sici), the hyperbolic sine and cosine integrals (shichi) and the dilogarithm (spence), each composed from exp, log and
fixed-length series or continued fractions in plain krn code. Each keeps scipy's special cases."""

from krn import math
from krn._internals.forms import Binary, Unary
from krn._internals.operation import operation
from krn.frontend.kernel import kernel
from krn.types.numbers.floating import fp


@kernel
def _e1_series[F: fp](x: F) -> F:
    """E1(x) = -gamma - log(x) - sum of (-x)**k / (k * k!) over k, for 0 < x at most 1/2, where no term exceeds the
    result in size, so the sum does not cancel."""
    power = x * 0.0 + 1.0
    total = x * 0.0
    for k in range(1, 25):
        power = power * -x / k
        total = total + power / k
    return -0.5772156649015329 - math.log(x) - total  # gamma, Euler's constant


@kernel
def _e1_fraction[F: fp](x: F) -> F:
    """exp(-x) over the continued fraction of e**x E1(x), evaluated backward from depth 80: t_k = (x + 2k + 1) minus
    (k + 1)**2 over t_(k+1), for x above 1/2, where the fraction converges fast enough for float32."""
    t = x + 401.0
    for j in range(200):
        k = 199 - j
        t = (x + (2 * k + 1)) - (k + 1) * (k + 1) / t
    return math.exp(-x) / t


@kernel
def _ei_series[F: fp](x: F) -> F:
    """Ei(x) = gamma + log(x) + sum of x**k / (k * k!) over k, for 0 < x at most 40: every term is positive, so the sum
    is accurate, and 110 terms reach far below float32 precision at 40."""
    power = x * 0.0 + 1.0
    total = x * 0.0
    for k in range(1, 111):
        power = power * x / k
        total = total + power / k
    return 0.5772156649015329 + math.log(x) + total  # gamma, Euler's constant


@kernel
def _ei_tail_sum[F: fp](x: F) -> F:
    """1 + sum of k! / x**k over 20 terms: the asymptotic series of x e**-x Ei(x), for x above 40."""
    scale = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 21):
        scale = scale * k / x
        total = total + scale
    return total


@kernel
def _ei_asymptotic[F: fp](x: F) -> F:
    """e**x / x times the tail sum, for x above 40; beyond 88 the exponential is taken in two factors, so the result
    overflows only where it does."""
    return math.where(
        x > 88.0,
        math.exp(x - 88.0) * (1.6516362549940e38 * _ei_tail_sum(x) / x),
        math.exp(x) * _ei_tail_sum(x) / x,
    )


@kernel
def _half_ei_asymptotic[F: fp](x: F) -> F:
    """Ei(x) / 2 for x above 40, as e**(x - 88 - ln 2) times e**88 over x times the tail sum, so that half of an Ei
    that overflows float32 still fits."""
    return math.exp(x - 88.0 - 0.6931471805599453) * (1.6516362549940e38 * _ei_tail_sum(x) / x)


@kernel
def _expn_fraction[F: fp](x: F, n: F) -> F:
    """E_n(x) as e**-x over t_0, where t_i = (x + n + 2i) minus (i + 1)(n + i) over t_(i+1) is the continued fraction
    evaluated backward from depth 60; for x above 1, where it converges fast for every order up to 64."""
    t = x + n + 400.0
    for j in range(200):
        i = 199 - j
        t = (x + (n + 2 * i)) - (i + 1) * (n + i) / t
    return math.exp(-x) / t


@kernel
def _expn_recurrence[F: fp](x: F, n: F) -> F:
    """E_n(x) for 0 < x at most 1, from E_1 by E_(k+1) = (e**-x - x E_k) / k, whose error factor x / k never exceeds
    one, so the error does not grow."""
    decay = math.exp(-x)
    value = exp1(x)
    result = math.where(n == 1.0, value, value * 0.0)
    for k in range(1, 64):
        value = (decay - x * value) / k
        result = math.where(n == k + 1, value, result)
    return result


@kernel
def _si_series[F: fp](x: F) -> F:
    """Si(x) = sum of (-1)**k x**(2k+1) / ((2k+1) (2k+1)!) over k, for 0 at most x at most 2.5: 20 terms reach float64
    there, and the largest term is 1.1, so the alternating sum loses less than one digit."""
    term = x
    total = x * 0.0
    for k in range(0, 20):
        total = total + term / (2 * k + 1)
        term = term * (-x * x) / ((2 * k + 2) * (2 * k + 3))
    return total


@kernel
def _ci_series[F: fp](x: F) -> F:
    """Ci(x) = gamma + log(x) + sum of (-1)**k x**(2k) / (2k (2k)!) over k at least 1, for 0 < x at most 2.5."""
    term = x * 0.0 + 1.0
    total = x * 0.0
    for k in range(1, 20):
        term = term * (-x * x) / ((2 * k - 1) * (2 * k))
        total = total + term / (2 * k)
    return 0.5772156649015329 + math.log(x) + total  # gamma, Euler's constant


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


@kernel
def _ci_si_tail[F: fp](x: F) -> tuple[F, F]:
    """Ci(x) and Si(x) above 2.5, from E1(ix) = -Ci(x) + i (Si(x) - pi/2), where E1(ix) = e**-ix over t_0 and t_k =
    (2k + 1 + ix) minus (k + 1)**2 over t_(k+1) is evaluated backward from depth 60 in complex arithmetic. The factor
    (k + 1)**2 is divided by |t|**2 first, so no product overflows a half-precision float."""
    tr = x * 0.0 + 121.0
    ti = x
    for j in range(60):
        k = 59 - j
        d = tr * tr + ti * ti
        scale = (k + 1) * (k + 1) / d
        tr, ti = (2 * k + 1) - scale * tr, x + scale * ti
    d = tr * tr + ti * ti
    c = math.cos(x)
    s = math.sin(x)
    re = (c * tr - s * ti) / d
    im = -(c * ti + s * tr) / d
    return -re, 1.5707963267948966 + im


@kernel
def _ci_si_asymptotic[F: fp](x: F) -> tuple[F, F]:
    """Ci(x) and Si(x) for x above 40, from their auxiliary series f = sum of (-1)**k (2k)! / x**(2k+1) and
    g = sum of (-1)**k (2k+1)! / x**(2k+2): Si = pi/2 - f cos x - g sin x and Ci = f sin x - g cos x."""
    f = x * 0.0
    g = x * 0.0
    f_term = 1.0 / x
    g_term = 1.0 / (x * x)
    for k in range(0, 10):
        f = f + f_term
        g = g + g_term
        f_term = f_term * (-(2 * k + 1) * (2 * k + 2)) / (x * x)
        g_term = g_term * (-(2 * k + 2) * (2 * k + 3)) / (x * x)
    c = math.cos(x)
    s = math.sin(x)
    return f * s - g * c, 1.5707963267948966 - f * c - g * s


@kernel
def _li2_small[F: fp](w: F) -> F:
    """Li2(w) = sum of w**k / k**2 over k, for 0 at most w at most 1/2, where the series is accurate."""
    power = w
    total = w * 0.0
    for k in range(1, 40):
        total = total + power / (k * k)
        power = power * w
    return total


@kernel
def _li2_pair[F: fp](v: F, w: F) -> F:
    """Li2(v) for 0 at most v at most 1, given w = 1 - v exactly: the series for v at most 1/2, and the reflection
    pi**2/6 - log(v) log(w) - Li2(w) above it."""
    return math.where(
        v <= 0.5,
        _li2_small(v),
        1.6449340668482264 - math.where(w > 0.0, math.log(v) * math.log(w), 0.0) - _li2_small(w),
    )


@Unary
@operation
def exp1[F: fp](x: F) -> F:
    """The exponential integral E1, the integral of e**-t / t from x to infinity: NaN below zero, infinity at zero, zero
    at infinity (scipy exp1).

    Precise, measured on apple_m4 over a dense grid of float32 values: 3 ulp.
    """
    return math.where(
        x > 0.5,
        _e1_fraction(x),
        math.where(x > 0.0, _e1_series(x), math.where(x == 0.0, math.inf, math.nan)),
    )


@Unary
@operation
def expi[F: fp](x: F) -> F:
    """The exponential integral Ei, the principal value of the integral of e**t / t; -E1(-x) below zero, -infinity at
    zero, and the sign of zero kept as scipy keeps it (scipy expi).

    Approximate, measured on apple_m4 over a dense grid of float32 values: 9 ulp where the magnitude is at least 0.1,
    and an absolute error of 1e-7 below that, near its zero at x about 0.3725, where the terms of the series cancel
    (5.8e-8 measured on apple_m4, and 6.5e-8 on NVIDIA's sm_120a, whose rounding differs there).
    """
    return math.where(
        x < 0.0,
        -exp1(-x),
        math.where(
            x == 0.0,
            -math.inf,
            math.where(x == math.inf, math.inf, math.where(x <= 40.0, _ei_series(x), _ei_asymptotic(x))),
        ),
    )


@Binary
@operation
def expn[F: fp](n: F, x: F) -> F:
    """The generalized exponential integral E_n(x) for an integer order n from 0 to 64, given as a float with an
    integer value: e**-x / x for n = 0, E1 for n = 1, 1 / (n - 1) at x = 0 for n at least 2, and NaN for a negative x,
    a non-integer n, or an order above 64 (scipy expn).

    Precise, measured on apple_m4 over a dense grid of float32 pairs (orders 0 to 64, x from 0 to large): 14 ulp,
    the worst at the continued fraction's entry near x = 25.
    """
    # Named steps, not one nested expression: ty's check time grows exponentially with the depth of nested calls of an
    # overloaded function (https://github.com/astral-sh/ty/issues/5041), and four nested `where` calls never finished.
    invalid = (x < 0.0) or (n < 0.0) or (n > 64.0) or (n != math.floor(n))
    tail = math.where(x > 1.0, _expn_fraction(x, n), _expn_recurrence(x, n))
    positive = math.where(n == 0.0, math.exp(-x) / x, tail)
    at_zero = math.where(n < 2.0, math.inf, 1.0 / (n - 1.0))
    return math.where(invalid, math.nan, math.where(x == 0.0, at_zero, positive))


@operation
def sici[F: fp](x: F) -> tuple[F, F]:
    """The sine integral Si and the cosine integral Ci, as the pair (Si(x), Ci(x)): Si is odd, Ci is even, Ci is
    -infinity at zero, and both are NaN at NaN (scipy sici).

    Approximate, measured on apple_m4 over a dense grid of float32 values: Si within 1 ulp; Ci within 41 ulp where its
    magnitude is at least 0.1, and an absolute error of 2e-7 below that, near its zero at x about 0.6165 (7.7e-8
    measured on apple_m4, at x = -0.6, and 3.5e-8 on neon).
    """
    ax = math.abs(x)
    small_si = _si_series(ax)
    small_ci = _ci_series(ax)
    mid_ci, mid_si = _ci_si_tail(ax)
    far_ci, far_si = _ci_si_asymptotic(ax)
    si = math.where(ax <= 2.5, small_si, math.where(ax <= 40.0, mid_si, far_si))
    ci = math.where(ax <= 2.5, small_ci, math.where(ax <= 40.0, mid_ci, far_ci))
    si = math.where(ax == math.inf, 1.5707963267948966, si)
    ci = math.where(ax == math.inf, 0.0, ci)
    return math.where(x < 0.0, -si, si), math.where(ax == 0.0, -math.inf, math.where(x == -math.inf, math.nan, ci))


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


@Unary
@operation
def spence[F: fp](z: F) -> F:
    """The dilogarithm on the real axis, the integral of log(t) / (1 - t) from 1 to z, which is Li2(1 - z): pi**2 / 6 at
    zero, zero at one, and NaN below zero and at infinity (scipy spence).

    Precise, measured on apple_m4 over a dense grid of float32 values: 4 ulp.
    """
    v = (z - 1.0) / z
    above = math.where(z == 1.0, 0.0, -_li2_pair(v, 1.0 / z) - 0.5 * math.log(z) * math.log(z))
    return math.where(
        (z < 0.0) or (z == math.inf),
        math.nan,
        math.where(
            z >= 1.0,
            above,
            math.where(
                z >= 0.5,
                _li2_small(1.0 - z),
                math.where(
                    z == 0.0, 1.6449340668482264, 1.6449340668482264 - math.log(1.0 - z) * math.log(z) - _li2_small(z)
                ),
            ),
        ),
    )
