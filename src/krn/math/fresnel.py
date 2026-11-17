"""The Fresnel integrals S(x) = integral of sin(pi t**2 / 2) and C(x) = integral of cos(pi t**2 / 2) over [0, x] of
scipy.special (fresnel), as the pair (S(x), C(x)), both odd, both one half at infinity. The power series serves |x| at
most 1.6, composite 12-point Gauss-Legendre over 32 panels serves 1.6 to 5 (each panel is at most 5/32 long, where the
rule is exact to float64 rounding), and the Abramowitz and Stegun 7.3.9 and 7.3.10 asymptotic auxiliary functions serve
beyond 5 with the phase pi x**2 / 2 reduced exactly modulo 2 pi."""

from krn import math
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.frontend.kernel import kernel
from krn.types import f32
from krn.types.numbers.floating import fp


@kernel
def _half_pi_square[F: fp](t: F) -> F:
    """The phase pi t**2 / 2 modulo 2 pi: t**2 is split into its float product and its exact fma error, and the
    product is reduced modulo 4 exactly, so the phase carries no rounding of t**2 however large t is."""
    hi = t * t
    return (math.pi * 0.5) * (hi - 4.0 * math.floor(hi * 0.25) + math.fma(t, t, -hi))


@kernel
def _fresnel_series[F: fp](x: F) -> tuple[F, F]:
    """S(x) and C(x) for 0 at most x at most 1.6 by their Maclaurin series in a = pi x**2 / 2 (Abramowitz and
    Stegun 7.3.1 and 7.3.2): C = x sum (-1)**k a**(2k) / ((2k)! (4k + 1)) and S = (pi / 2) x**3 sum (-1)**k
    a**(2k) / ((2k + 1)! (4k + 3)), 24 terms, accurate to float64 rounding below 1.6 (largest term about 10)."""
    a = x * x * (math.pi * 0.5)
    t = x * 0.0 + 1.0
    csum = t
    ssum = t / 3.0
    for k in range(1, 25):
        t = t * (-a * a) / ((2 * k) * (2 * k - 1))
        csum = csum + t / (4 * k + 1)
        ssum = ssum + t / ((2 * k + 1) * (4 * k + 3))
    return (math.pi * 0.5) * x * x * x * ssum, x * csum


@kernel
def _fresnel_quadrature[F: fp](x: F) -> tuple[F, F]:
    """S(x) and C(x) for 1.6 below x at most 5 by composite 12-point Gauss-Legendre over 32 panels of [0, x]: on
    each panel the integrand is cos or sin of pi t**2 / 2, smooth over a length of at most 5/32, where the 12-point
    rule is exact to float64 rounding. The nodes and weights are those of numpy.polynomial.legendre.leggauss(12)."""
    h = x * 0.03125
    hh = h * 0.5
    c = x * 0.0
    s = x * 0.0
    for p in range(32):
        mid = h * p + hh
        pc = x * 0.0
        ps = x * 0.0
        t = mid + hh * -0.9815606342467192
        ph = _half_pi_square(t)
        w = hh * 0.04717533638651128
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * -0.9041172563704748
        ph = _half_pi_square(t)
        w = hh * 0.10693932599531876
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * -0.7699026741943047
        ph = _half_pi_square(t)
        w = hh * 0.16007832854334636
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * -0.5873179542866175
        ph = _half_pi_square(t)
        w = hh * 0.2031674267230659
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * -0.3678314989981802
        ph = _half_pi_square(t)
        w = hh * 0.2334925365383549
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * -0.12523340851146894
        ph = _half_pi_square(t)
        w = hh * 0.24914704581340297
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * 0.12523340851146894
        ph = _half_pi_square(t)
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * 0.3678314989981802
        ph = _half_pi_square(t)
        w = hh * 0.2334925365383549
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * 0.5873179542866175
        ph = _half_pi_square(t)
        w = hh * 0.2031674267230659
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * 0.7699026741943047
        ph = _half_pi_square(t)
        w = hh * 0.16007832854334636
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * 0.9041172563704748
        ph = _half_pi_square(t)
        w = hh * 0.10693932599531876
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        t = mid + hh * 0.9815606342467192
        ph = _half_pi_square(t)
        w = hh * 0.04717533638651128
        pc = pc + w * math.cos(ph)
        ps = ps + w * math.sin(ph)
        c = c + pc
        s = s + ps
    return s, c


@kernel
def _fresnel_asymptotic[F: fp](x: F) -> tuple[F, F]:
    """S(x) and C(x) for x above 5 from the auxiliary functions f and g (Abramowitz and Stegun 7.3.9 and 7.3.10):
    f = (1 / (pi x)) sum (-1)**n (4n - 1)!! / (pi x**2)**(2n) and g = (1 / (pi**2 x**3)) sum (-1)**n (4n + 1)!! /
    (pi x**2)**(2n), eight terms (the first omitted one is below float64 rounding at x = 5), with C = 1/2 + f sin(phi)
    - g cos(phi) and S = 1/2 - f cos(phi) - g sin(phi), phi = pi x**2 / 2 reduced by _half_pi_square."""
    w = 1.0 / (math.pi * x * x)
    w2 = w * w
    fs = x * 0.0 + 1.0
    gs = fs
    ft = fs
    gt = fs
    for n in range(1, 9):
        ft = ft * (-(4 * n - 1) * (4 * n - 3)) * w2
        gt = gt * (-(4 * n + 1) * (4 * n - 1)) * w2
        fs = fs + ft
        gs = gs + gt
    f = fs / (math.pi * x)
    g = gs / (math.pi * math.pi * x * x * x)
    phi = _half_pi_square(x)
    sn = math.sin(phi)
    cs = math.cos(phi)
    return 0.5 - f * cs - g * sn, 0.5 + f * sn - g * cs


@operation
def fresnel[F: fp](x: F) -> tuple[F, F]:
    """The Fresnel integrals as the pair (S(x), C(x)), both odd, both one half at plus infinity and minus one half at
    minus infinity, and NaN at NaN (scipy fresnel). The integrals are the series, the 32-panel Gauss-Legendre quadrature
    and the asymptotic auxiliary functions, by |x| at most 1.6, at most 5 and beyond (see the module docstring).

    Approximate, measured on apple_m4 in float32 against scipy.special.fresnel over |x| up to 1e5: absolute error
    2.3e-7 for |x| at most 1.6, 1.6e-6 for 1.6 to 5 and 6.9e-8 beyond 5 (the integration test holds 5e-7, 2.5e-6 and
    2e-7). On neon in float64 it agrees with scipy within 4e-14 up to |x| = 1e3 and with mpmath within 5e-16 at the
    points checked; scipy's own error reaches 3e-12 near 1e5.
    """
    ax = math.abs(x)
    s0, c0 = _fresnel_series(ax)
    s1, c1 = _fresnel_quadrature(ax)
    s2, c2 = _fresnel_asymptotic(ax)
    s = math.where(ax <= 1.6, s0, math.where(ax <= 5.0, s1, s2))
    c = math.where(ax <= 1.6, c0, math.where(ax <= 5.0, c1, c2))
    s = math.where(ax == math.inf, 0.5, s)
    c = math.where(ax == math.inf, 0.5, c)
    s = math.where(x < 0.0, -s, s)
    c = math.where(x < 0.0, -c, c)
    return math.where(x != x, math.nan, s), math.where(x != x, math.nan, c)


@specialize(fresnel, Target, operands=frozenset({F16}))
def _fresnel_half[F: fp](x: F) -> tuple[F, F]:
    """Half precision computed in float32 and rounded once: the squared argument overflows a half above 255."""
    s, c = fresnel(x.to(f32))
    return s.to(x.dtype), c.to(x.dtype)
