from ... import math
from ..._internals.operation import operation
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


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
