"""The elliptic integrals and Jacobi elliptic functions of scipy.special, as plain krn code. The complete integrals come
from the arithmetic-geometric mean; the incomplete ones and the Carlson forms (elliprc, elliprd, elliprf, elliprg,
elliprj) use Carlson's duplication algorithms with a fixed count of rounds, which converge geometrically (a factor of
four per round), so twelve rounds reach float32 precision. ellipj uses the Landen descent of Abramowitz and Stegun 16.4,
unrolled over six levels.

Measured on apple_m4 in float32 against scipy float64, as the maximum relative error over a seeded grid (the tests
assert the same metric with an absolute floor of 1e-6): ellipk 2.0e-7 on m in [0, 0.999] (test bound 1e-5); ellipe
4.0e-7 (1e-5); ellipkm1 2.4e-7 on p in [1e-6, 1] (1e-5); ellipkinc 9.3e-7 and ellipeinc 9.4e-7 on phi in [-3, 3] (1e-5);
elliprf 3.1e-7, elliprd 4.5e-7, elliprc 2.9e-7, elliprj 4.0e-7 on [0.01, 5] (1e-5); elliprg 1.4e-6 (5e-6); ellipj sn
9.6e-5 on u in [0, 5], m in [0, 0.999] (2e-4), and cn with an absolute error of 6e-7 (relative bound 3e-4)."""

from krn import math
from krn._internals.forms import Binary, Unary
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.math.gamma_beta import agm
from krn.types import f32
from krn.types.numbers.floating import fp


@operation
def _carlson_rf[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RF(x, y, z) = (1/2) integral of dt / sqrt((t + x)(t + y)(t + z)) over [0, inf), for x, y, z >= 0."""
    xt = x
    yt = y
    zt = z
    for _ in range(12):
        sx = math.sqrt(xt)
        sy = math.sqrt(yt)
        sz = math.sqrt(zt)
        lam = sx * (sy + sz) + sy * sz
        xt = 0.25 * (xt + lam)
        yt = 0.25 * (yt + lam)
        zt = 0.25 * (zt + lam)
    ave = (xt + yt + zt) / 3.0
    dx = 1.0 - xt / ave
    dy = 1.0 - yt / ave
    dz = 1.0 - zt / ave
    e2 = dx * dy - dz * dz
    e3 = dx * dy * dz
    return (
        1.0 + (0.041666666666666664 * e2 - 0.1 - 0.06818181818181818 * e3) * e2 + 0.07142857142857142 * e3
    ) / math.sqrt(ave)


@operation
def _carlson_rd[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RD(x, y, z) = (3/2) integral of dt / ((t + z) sqrt((t + x)(t + y)(t + z))) over [0, inf), for x, y >= 0
    and z > 0."""
    xt = x
    yt = y
    zt = z
    total = x * 0.0
    factor = x * 0.0 + 1.0
    for _ in range(12):
        sx = math.sqrt(xt)
        sy = math.sqrt(yt)
        sz = math.sqrt(zt)
        lam = sx * (sy + sz) + sy * sz
        total = total + factor / (sz * (zt + lam))
        factor = 0.25 * factor
        xt = 0.25 * (xt + lam)
        yt = 0.25 * (yt + lam)
        zt = 0.25 * (zt + lam)
    ave = 0.2 * (xt + yt + 3.0 * zt)
    dx = 1.0 - xt / ave
    dy = 1.0 - yt / ave
    dz = 1.0 - zt / ave
    ea = dx * dy
    eb = dz * dz
    ec = ea - eb
    ed = ea - 6.0 * eb
    ee = ed + ec + ec
    tail = factor * (
        1.0
        + ed * (-0.21428571428571427 + 0.10227272727272728 * ed - 0.17307692307692307 * dz * ee)
        + dz * (0.16666666666666666 * ee + dz * (-0.4090909090909091 * ec + dz * 0.11538461538461539 * ea))
    )
    return 3.0 * total + tail / (ave * math.sqrt(ave))


@operation
def _carlson_rc[F: fp](x: F, y: F) -> F:
    """Carlson's RC(x, y) = RF(x, y, y), for x >= 0 and y > 0."""
    xt = x
    yt = y
    for _ in range(12):
        lam = 2.0 * math.sqrt(xt) * math.sqrt(yt) + yt
        xt = 0.25 * (xt + lam)
        yt = 0.25 * (yt + lam)
    ave = (xt + 2.0 * yt) / 3.0
    s = (yt - ave) / ave
    return (1.0 + s * s * math.polyval(s, (0.3, 0.14285714285714285, 0.375, 0.4090909090909091))) / math.sqrt(ave)


@operation
def _carlson_rj[F: fp](x: F, y: F, z: F, p: F) -> F:
    """Carlson's RJ(x, y, z, p) for x, y, z >= 0 and p > 0, by the duplication with RC for each correction term."""
    xt = x
    yt = y
    zt = z
    pt = p
    total = x * 0.0
    factor = x * 0.0 + 1.0
    for _ in range(12):
        sx = math.sqrt(xt)
        sy = math.sqrt(yt)
        sz = math.sqrt(zt)
        lam = sx * (sy + sz) + sy * sz
        root = pt * (sx + sy + sz) + sx * sy * sz
        alpha = root * root
        beta = pt * (pt + lam) * (pt + lam)
        total = total + factor * _carlson_rc(alpha, beta)
        factor = 0.25 * factor
        xt = 0.25 * (xt + lam)
        yt = 0.25 * (yt + lam)
        zt = 0.25 * (zt + lam)
        pt = 0.25 * (pt + lam)
    ave = 0.2 * (xt + yt + zt + 2.0 * pt)
    dx = 1.0 - xt / ave
    dy = 1.0 - yt / ave
    dz = 1.0 - zt / ave
    dp = 1.0 - pt / ave
    ea = dx * (dy + dz) + dy * dz
    eb = dx * dy * dz
    ec = dp * dp
    ed = ea - 3.0 * ec
    ee = eb + 2.0 * dp * (ea - ec)
    tail = factor * (
        1.0
        + ed * (-0.21428571428571427 + 0.13636363636363635 * ed - 0.10096153846153846 * ee)
        + eb * (0.3333333333333333 + dp * (-0.13636363636363635 + dp * 0.11538461538461539))
        + dp * ea * (0.3333333333333333 - dp * 0.13636363636363635)
        - 0.3333333333333333 * dp * ec
    )
    return 3.0 * total + tail / (ave * math.sqrt(ave))


@operation
def elliprf[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RF(x, y, z), for x, y, z >= 0; a negative argument gives NaN, and the integral diverges to infinity
    when two of them are zero."""
    two_zero = ((x == 0.0) and (y == 0.0)) or ((x == 0.0) and (z == 0.0)) or ((y == 0.0) and (z == 0.0))
    value = math.where(two_zero, x * 0.0 + math.inf, _carlson_rf(x, y, z))
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), value, math.nan)


@operation
def elliprc[F: fp](x: F, y: F) -> F:
    """Carlson's degenerate integral RC(x, y) = RF(x, y, y), for x >= 0 and y > 0; any other argument gives NaN."""
    return math.where((x >= 0.0) and (y > 0.0), _carlson_rc(x, y), math.nan)


@operation
def elliprd[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RD(x, y, z), for x, y, z >= 0; a negative argument gives NaN, and the integral diverges to infinity at
    z = 0 and at x = y = 0."""
    diverges = (z == 0.0) or ((x == 0.0) and (y == 0.0))
    value = math.where(diverges, x * 0.0 + math.inf, _carlson_rd(x, y, z))
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), value, math.nan)


@operation
def elliprj[F: fp](x: F, y: F, z: F, p: F) -> F:
    """Carlson's RJ(x, y, z, p), for x, y, z >= 0 and p > 0; a negative argument or p = 0 gives NaN, and the integral
    diverges to infinity when two of x, y, z are zero."""
    two_zero = ((x == 0.0) and (y == 0.0)) or ((x == 0.0) and (z == 0.0)) or ((y == 0.0) and (z == 0.0))
    value = math.where(two_zero, x * 0.0 + math.inf, _carlson_rj(x, y, z, p))
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0) and (p > 0.0), value, math.nan)


@operation
def elliprg[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RG(x, y, z) = (z RF(x, y, z) - (x - z)(y - z) RD(x, y, z) / 3 + sqrt(x y / z)) / 2, for x, y, z >= 0; a
    negative argument gives NaN. RG is symmetric, so a zero moves into the first slot, where the formula has no pole:
    RG(0, 0, z) = sqrt(z) / 2, and RG(0, 0, 0) = 0."""
    p = math.where(z > 0.0, z, math.where(x > 0.0, x, y))
    a = math.where(z > 0.0, x, z)
    b = math.where((z > 0.0) or (x > 0.0), y, z)
    value = 0.5 * (p * _carlson_rf(a, b, p) - (a - p) * (b - p) * _carlson_rd(a, b, p) / 3.0 + math.sqrt(a * b / p))
    rg = math.where((a == 0.0) and (b == 0.0), 0.5 * math.sqrt(p), value)
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), rg, math.nan)


@operation
def ellipkm1[F: fp](p: F) -> F:
    """The complete elliptic integral K(m) at m = 1 - p, that is pi / (2 agm(1, sqrt p)), for p >= 0, which keeps its
    accuracy as p approaches zero; any other argument gives NaN. Infinity at p = 0."""
    return math.where(
        p > 0.0,
        1.5707963267948966 / agm(1.0 + p * 0.0, math.sqrt(p)),
        math.where(p == 0.0, p * 0.0 + math.inf, math.nan),
    )


@Unary
@operation
def ellipk[F: fp](m: F) -> F:
    """The complete elliptic integral of the first kind K(m), the integral of dt / sqrt(1 - m sin(t)**2) over [0, pi/2],
    for
    m < 1 by pi / (2 agm(1, sqrt(1 - m))); infinity at m = 1, and NaN above it."""
    return math.where(
        m < 1.0,
        1.5707963267948966 / agm(1.0 + m * 0.0, math.sqrt(1.0 - m)),
        math.where(m == 1.0, m * math.inf, math.nan),
    )


@Unary
@operation
def ellipe[F: fp](m: F) -> F:
    """The complete elliptic integral of the second kind E(m), for m <= 1 by the arithmetic-geometric mean with the
    Gauss sum: E = K (1 - sum of 2**(n-1) c_n**2); E(1) = 1, and NaN above one."""
    a = m * 0.0 + 1.0
    b = math.sqrt(1.0 - m)
    c = math.sqrt(m)
    total = 0.5 * c * c
    power = m * 0.0 + 1.0
    for _ in range(12):
        c = 0.5 * (a - b)
        total = total + power * c * c
        power = power * 2.0
        next_a = 0.5 * (a + b)
        b = math.sqrt(a * b)
        a = next_a
    k = 1.5707963267948966 / a
    return math.where(m < 1.0, k * (1.0 - total), math.where(m == 1.0, m * 0.0 + 1.0, math.nan))


@operation
def _incomplete_reduced[F: fp](phi: F, m: F) -> F:
    """F(phi | m) for |phi| <= pi / 2: sin(phi) RF(cos**2 phi, 1 - m sin**2 phi, 1)."""
    s = math.sin(phi)
    c = math.cos(phi)
    return s * _carlson_rf(c * c, 1.0 - m * s * s, 1.0 + m * 0.0)


@operation
def _second_reduced[F: fp](phi: F, m: F) -> F:
    """E(phi | m) for |phi| <= pi / 2: sin(phi) RF(...) - (m / 3) sin(phi)**3 RD(...), with the RF and RD arguments of
    the first kind."""
    s = math.sin(phi)
    c = math.cos(phi)
    x = c * c
    y = 1.0 - m * s * s
    return s * _carlson_rf(x, y, 1.0 + m * 0.0) - (m / 3.0) * s * s * s * _carlson_rd(x, y, 1.0 + m * 0.0)


@Binary
@operation
def ellipkinc[F: fp](phi: F, m: F) -> F:
    """The incomplete elliptic integral of the first kind F(phi | m) = integral of dt / sqrt(1 - m sin(t)**2) from 0 to
    phi, for m <= 1; any larger m gives NaN. The period pi is reduced first, so any finite phi works, and F(0 | m) is
    zero even at m = 1, where K is infinite; a NaN gives NaN."""
    periods = math.floor(phi / 3.141592653589793 + 0.5)
    reduced = phi - periods * 3.141592653589793
    value = _incomplete_reduced(reduced, m) + math.where(periods == 0.0, phi * 0.0, 2.0 * periods * ellipk(m))
    return math.where(m <= 1.0, value, math.nan)


@Binary
@operation
def ellipeinc[F: fp](phi: F, m: F) -> F:
    """The incomplete elliptic integral of the second kind E(phi | m) = integral of sqrt(1 - m sin(t)**2) from 0 to phi,
    for 0 <= m <= 1. The period pi is reduced first, so any finite phi works; a NaN gives NaN."""
    periods = math.floor(phi / 3.141592653589793 + 0.5)
    reduced = phi - periods * 3.141592653589793
    return _second_reduced(reduced, m) + 2.0 * periods * ellipe(m)


@operation
def ellipj[F: fp](u: F, m: F) -> tuple[F, F, F, F]:
    """The Jacobi elliptic functions (sn, cn, dn, ph) of u with parameter m, for 0 <= m <= 1: ph is the amplitude, sn is
    sin(ph), cn is cos(ph), and dn is sqrt(1 - m sn**2). Landen's descent of the arithmetic-geometric mean, six levels,
    which degenerates at m = 1, where the functions are tanh(u), sech(u), sech(u) and the amplitude atan(sinh(u))."""
    a0 = m * 0.0 + 1.0
    b0 = math.sqrt(1.0 - m)
    a1 = 0.5 * (a0 + b0)
    b1 = math.sqrt(a0 * b0)
    c1 = 0.5 * (a0 - b0)
    a2 = 0.5 * (a1 + b1)
    b2 = math.sqrt(a1 * b1)
    c2 = 0.5 * (a1 - b1)
    a3 = 0.5 * (a2 + b2)
    b3 = math.sqrt(a2 * b2)
    c3 = 0.5 * (a2 - b2)
    a4 = 0.5 * (a3 + b3)
    b4 = math.sqrt(a3 * b3)
    c4 = 0.5 * (a3 - b3)
    a5 = 0.5 * (a4 + b4)
    b5 = math.sqrt(a4 * b4)
    c5 = 0.5 * (a4 - b4)
    a6 = 0.5 * (a5 + b5)
    c6 = 0.5 * (a5 - b5)
    phi6 = 64.0 * a6 * u
    phi5 = 0.5 * (phi6 + math.asin(c6 / a6 * math.sin(phi6)))
    phi4 = 0.5 * (phi5 + math.asin(c5 / a5 * math.sin(phi5)))
    phi3 = 0.5 * (phi4 + math.asin(c4 / a4 * math.sin(phi4)))
    phi2 = 0.5 * (phi3 + math.asin(c3 / a3 * math.sin(phi3)))
    phi1 = 0.5 * (phi2 + math.asin(c2 / a2 * math.sin(phi2)))
    phi0 = 0.5 * (phi1 + math.asin(c1 / a1 * math.sin(phi1)))
    at_one = m == 1.0
    sn = math.where(at_one, math.tanh(u), math.sin(phi0))
    cn = math.where(at_one, 1.0 / math.cosh(u), math.cos(phi0))
    dn = math.where(at_one, 1.0 / math.cosh(u), math.sqrt(1.0 - m * sn * sn))
    ph = math.where(at_one, math.atan(math.sinh(u)), phi0)
    return sn, cn, dn, ph


@specialize(ellipj, Target, operands=frozenset({F16}))
def _ellipj_half[F: fp](u: F, m: F) -> tuple[F, F, F, F]:
    """Half precision computed in float32 and rounded once: the descent loses the digits a half cannot hold."""
    sn, cn, dn, phi = ellipj(u.to(f32), m.to(f32))
    return sn.to(u.dtype), cn.to(u.dtype), dn.to(u.dtype), phi.to(u.dtype)
