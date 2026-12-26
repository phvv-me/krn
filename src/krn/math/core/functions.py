import numpy as np

from ..._internals.forms import Folded, Modulus, Normalized, Pair, Predicate, Quotient, Scaled
from ...compiler.dtypes import U32, U64
from ...frontend.kernel import Kernel
from ...runtime.api import Device
from ...types import R, Z
from ...types.numbers.integer import i64, u1
from ...types.numbers.scalar import Ordered
from ..half_directed import _is_finite, _parts
from ..half_fused import _placed
from ._base import (
    NV,
    Apple,
    Binary,
    Integer,
    Tensor,
    Tile,
    Unary,
    Vector,
    empty_like,
    f32,
    f64,
    fp,
    i32,
    items,
    kernel,
    math,
    native,
    operation,
    u16,
    u32,
    u64,
)
from ._broadcast import _broadcast
from ._characteristic import _characteristic
from ._characteristic_value import _characteristic_value
from ._exp_double import _exp_double
from ._exp_f64_lanes import _exp_f64_lanes
from ._lame_eigenvalue import _lame_eigenvalue
from ._loggamma_one_to_two import _loggamma_one_to_two
from ._row import _row
from ._scalars import _scalars
from ._shifted import _shifted
from ._sin_cos_f64_lanes import _sin_cos_f64_lanes
from ._sin_cos_lanes import _sin_cos_lanes
from ._sin_cos_wide import _sin_cos_wide
from ._spheroidal_characteristic import _spheroidal_characteristic
from ._spheroidal_characteristic_value import _spheroidal_characteristic_value
from ._stirling_series import _stirling_series
from .abs import abs
from .digamma import digamma
from .exp import exp
from .fma import fma
from .gammaln import gammaln
from .j0 import j0
from .j1 import j1
from .sqrt import sqrt


@kernel
def _airy_series[F: fp](x: F) -> tuple[F, F, F, F]:
    """Ai, Ai', Bi and Bi' for -2 at most x at most 0.5 from the Maclaurin series of f and g (Abramowitz and Stegun
    10.4.2 to 10.4.5): Ai = c1 f - c2 g and Bi = sqrt(3) (c1 f + c2 g), with c1 = Ai(0) and c2 = -Ai'(0), twelve
    terms."""
    w = x * x * x
    one = x * 0.0 + 1.0
    fk = one
    uk = one
    tk = one * (1.0 / 6.0)
    f = one
    g = one
    fd = one * 0.0
    gd = one
    for k in range(1, 13):
        fk = fk * w / ((3 * k - 1) * (3 * k))
        uk = uk * w / ((3 * k) * (3 * k + 1))
        f = f + fk
        g = g + uk
        fd = fd + (3 * k) * tk
        gd = gd + (3 * k + 1) * uk
        tk = tk * w / ((3 * k + 2) * (3 * k + 3))
    c1 = 0.3550280538878172
    c2 = 0.2588194037928068
    s3 = 1.7320508075688772
    gx = x * g
    f_prime = x * x * fd
    return c1 * f - c2 * gx, c1 * f_prime - c2 * gd, s3 * (c1 * f + c2 * gx), s3 * (c1 * f_prime + c2 * gd)


@kernel
def _airy_bessel[F: fp](x: F) -> tuple[F, F, F, F]:
    """The scaled values eAi = Ai e**zeta, eAi' = Ai' e**zeta, eBi = Bi e**-zeta and eBi' = Bi' e**-zeta for 0.5 below
    x at most 9.5, zeta = 2/3 x**1.5: Ai = sqrt(x/3) K_{1/3}(zeta) / pi, Ai' = -x K_{2/3}(zeta) / (pi sqrt 3), Bi =
    sqrt(x/3) (I_{-1/3}(zeta) + I_{1/3}(zeta)) and Bi' = x (I_{-2/3}(zeta) + I_{2/3}(zeta)) / sqrt 3 (DLMF 9.6.2 and
    9.6.6)."""
    z = x * math.sqrt(x) * (2.0 / 3.0)
    ez = math.exp(z)
    n1 = z * 0.0 + 0.3333333333333333
    n2 = z * 0.0 + 0.6666666666666666
    eai = math.sqrt(x / 3.0) / math.pi * math.kv(n1, z) * ez
    eaip = -(x / (math.pi * 1.7320508075688772)) * math.kv(n2, z) * ez
    ebi = math.sqrt(x / 3.0) * (math.iv(-n1, z) + math.iv(n1, z)) / ez
    ebip = x / 1.7320508075688772 * (math.iv(-n2, z) + math.iv(n2, z)) / ez
    return eai, eaip, ebi, ebip


@kernel
def _airy_asymptotic[F: fp](x: F) -> tuple[F, F, F, F]:
    """The scaled values eAi, eAi', eBi and eBi' for x above 9.5 from the A&S 10.4.59 to 10.4.62 series in
    zeta = 2/3 x**1.5, thirty terms: t_j = u_j zeta**-j, each term formed from the previous one by the recurrence
    for u_j (no power of zeta is formed on its own), and the derivative terms w_j = -(6j + 1) / (6j - 1) t_j."""
    z = x * math.sqrt(x) * (2.0 / 3.0)
    q = math.sqrt(math.sqrt(x))
    one = math.abs(math.copysign(1.0, x))
    t = one
    ea = one
    eb = one
    da = one
    db = one
    sa = -one
    for j in range(1, 31):
        t = t * ((6 * j - 5) * (6 * j - 3) * (6 * j - 1)) / ((2 * j - 1) * 216 * j * z)
        wj = -(6 * j + 1) * t / (6 * j - 1)
        ea = ea + sa * t
        eb = eb + t
        da = da + sa * wj
        db = db + wj
        sa = -sa
    sp = 1.7724538509055160
    return ea / (2.0 * sp * q), -q * da / (2.0 * sp), eb / (sp * q), q * db / sp


@kernel
def _airy_phase[F: fp](z: F) -> F:
    """zeta - pi/4 modulo 2 pi for zeta = 2/3 z**1.5 and z above 0, with the cycles of zeta removed to about 1e-8
    absolute: z**1.5 is the float pair p + d from sqrt(z) and its exact residual, and q = zeta / (2 pi) is the pair q_hi
    + q_err with 1/(3 pi) split into two float32 constants, so k = round(q_hi) and f = (q_hi - k) + q_err hold the
    fraction of a cycle to about 1e-10; the phase is 2 pi f - pi/4, with 2 pi split the same way."""
    s = math.sqrt(z)
    r = math.fma(-s, s, z)
    sl = r / (2.0 * s)
    p = z * s
    pe = math.fma(z, s, -p)
    d = pe + z * sl
    ch = 0.10610329359769821
    cl = 1.7968986788426674e-09
    q_hi = p * ch
    q_err = math.fma(p, ch, -q_hi) + (p * cl + d * ch)
    k = math.floor(q_hi + 0.5)
    f = (q_hi - k) + q_err
    tph = 6.2831854820251465
    tpl = -1.748455600074497e-07
    return f * tph + f * tpl - math.pi * 0.25


@kernel
def _airy_negative[F: fp](z: F) -> tuple[F, F, F, F]:
    """Ai, Ai', Bi and Bi' at -z for z above 9.5 from the A&S 10.4.60 to 10.4.63 series in zeta = 2/3 z**1.5, thirty
    terms split by parity of the index: with phi = zeta - pi/4, Ai(-z) = (cos phi P + sin phi Q) / (sqrt(pi) z**(1/4))
    and Bi(-z) = (cos phi Q - sin phi P) / (sqrt(pi) z**(1/4)), where P and Q are the even and odd sums of
    (-1)**floor(j/2) u_j zeta**-j; the derivatives take the same sums of the w_j."""
    zeta = z * math.sqrt(z) * (2.0 / 3.0)
    one = z * 0.0 + 1.0
    t = one
    s = one
    pu = one * 0.0
    qu = one * 0.0
    pv = one * 0.0
    qv = one * 0.0
    for m in range(0, 15):
        pu = pu + s * t
        pv = pv + s * t * -(12 * m + 1) / (12 * m - 1)
        t = t * ((12 * m + 1) * (12 * m + 3) * (12 * m + 5)) / ((4 * m + 1) * 216 * (2 * m + 1) * zeta)
        qu = qu + s * t
        qv = qv + s * t * -(12 * m + 7) / (12 * m + 5)
        t = t * ((12 * m + 7) * (12 * m + 9) * (12 * m + 11)) / ((4 * m + 3) * 216 * (2 * m + 2) * zeta)
        s = -s
    phi = _airy_phase(z)
    cs = math.cos(phi)
    sn = math.sin(phi)
    q = math.sqrt(math.sqrt(z))
    sp = 1.7724538509055160
    return (
        (cs * pu + sn * qu) / (sp * q),
        q * (sn * pv - cs * qv) / sp,
        (cs * qu - sn * pu) / (sp * q),
        q * (cs * pv + sn * qv) / sp,
    )


@kernel
def _airy_band[F: fp](x: F) -> tuple[F, F, F, F]:
    """Ai, Ai', Bi and Bi' for -9.5 below x below -2 from the Bessel functions of order plus and minus 1/3 and 2/3 of
    zeta = 2/3 z**1.5 with z = -x (DLMF 9.6.6 and its derivatives): Ai(-z) = sqrt(z) (J(1/3) + J(-1/3)) / 3, Bi(-z) =
    sqrt(z/3) (J(-1/3) - J(1/3)), Ai'(-z) = z (J(2/3) - J(-2/3)) / 3 and Bi'(-z) = z (J(-2/3) + J(2/3)) / sqrt 3, all at
    zeta."""
    z = math.where(x < -2.0, math.where(x > -9.5, -x, 3.0), 3.0)
    zeta = z * math.sqrt(z) * (2.0 / 3.0)
    n13 = zeta * 0.0 + 0.3333333333333333
    n23 = zeta * 0.0 + 0.6666666666666666
    jp13 = math.jv(n13, zeta)
    jm13 = math.jv(-n13, zeta)
    jp23 = math.jv(n23, zeta)
    jm23 = math.jv(-n23, zeta)
    sq = math.sqrt(z)
    nan = math.nan
    ai = math.where(x != x, nan, sq * (jp13 + jm13) / 3.0)
    aip = math.where(x != x, nan, z * (jp23 - jm23) / 3.0)
    bi = math.where(x != x, nan, sq / 1.7320508075688772 * (jm13 - jp13))
    bip = math.where(x != x, nan, z * (jm23 + jp23) / 1.7320508075688772)
    return ai, aip, bi, bip


@kernel
def _airy_scaled[F: fp](x: F) -> tuple[F, F, F, F]:
    """Ai, Ai', Bi and Bi' scaled by e**zeta for Ai and e**-zeta for Bi on x above 0 (zeta = 2/3 x**1.5), and
    unscaled below: each region's kernel runs on an input clamped into its own range, so no branch sees a value it
    cannot take."""
    ea, eap, eb, ebp = _airy_bessel(math.where(x > 0.5, math.where(x <= 9.5, x, 9.5), 1.0))
    fa, fap, fb, fbp = _airy_asymptotic(math.where(x > 9.5, x, 9.5))
    sa, sap, sb, sbp = _airy_series(math.where(x >= -2.0, math.where(x <= 0.5, x, 0.5), 0.0))
    xs = math.where(x > 0.0, math.where(x <= 0.5, x, 0.5), 1.0)
    zs = xs * math.sqrt(xs) * (2.0 / 3.0)
    up = math.where(x > 0.0, math.exp(zs), 1.0)
    down = math.where(x > 0.0, math.exp(-zs), 1.0)
    na, nap, nb, nbp = _airy_negative(math.where(x < -9.5, -x, 9.5))
    ba, bap, bb, bbp = _airy_band(x)
    ai = math.where(x > 0.5, math.where(x > 9.5, fa, ea), math.where(x >= -2.0, sa * up, math.where(x <= -9.5, na, ba)))
    aip = math.where(
        x > 0.5, math.where(x > 9.5, fap, eap), math.where(x >= -2.0, sap * up, math.where(x <= -9.5, nap, bap))
    )
    bi = math.where(
        x > 0.5, math.where(x > 9.5, fb, eb), math.where(x >= -2.0, sb * down, math.where(x <= -9.5, nb, bb))
    )
    bip = math.where(
        x > 0.5, math.where(x > 9.5, fbp, ebp), math.where(x >= -2.0, sbp * down, math.where(x <= -9.5, nbp, bbp))
    )
    return ai, aip, bi, bip


@kernel
def _airy_unscaled[F: fp](x: F) -> tuple[F, F, F, F]:
    """Ai, Ai', Bi and Bi' unscaled: the scaled values times e**-zeta (Ai) and e**zeta (Bi) on x above 0, with zeta
    taken from x clamped positive so that the exponents are finite where the result is; Bi and Bi' are +infinity at
    x = +infinity."""
    ai, aip, bi, bip = _airy_scaled(x)
    xp = math.where(x > 0.0, x, 1.0)
    z = xp * math.sqrt(xp) * (2.0 / 3.0)
    down = math.where(x > 0.0, math.exp(-z), 1.0)
    up = math.where(x > 0.0, math.exp(z), 1.0)
    at_inf = x == math.inf
    return (
        ai * down,
        math.where(at_inf, 0.0, aip * down),
        math.where(at_inf, math.inf, bi * up),
        math.where(at_inf, math.inf, bip * up),
    )


@operation
def _absolute_difference[S: Integer](x: S, y: S) -> S:
    return x - y if x > y else y - x


@operation
def airy[F: fp](x: F) -> tuple[F, F, F, F]:
    """The Airy functions and their derivatives, (Ai(x), Ai'(x), Bi(x), Bi'(x)), as scipy's `airy`."""
    return _airy_unscaled(x)


@operation
def _airy_guess[F: fp](k: F, kind: F) -> F:
    """McMahon's start for the k-th zero of Ai (kind 0), Ai' (kind 1), Bi (kind 2) or Bi' (kind 3)."""
    derivative = math.floor(kind * 0.5) * 2.0 != kind
    shift = k * 0.0 + 3.0 if (kind == 1.0) or (kind == 2.0) else k * 0.0 + 1.0
    t = 3.141592653589793 * 0.375 * (4.0 * k - shift)
    c1 = k * 0.0 - 7.0 / 48.0 if derivative else k * 0.0 + 5.0 / 48.0
    c2 = k * 0.0 + 35.0 / 288.0 if derivative else k * 0.0 - 5.0 / 36.0
    return -math.exp((2.0 / 3.0) * math.log(t)) * (1.0 + c1 / (t * t) + c2 / (t * t * t * t))


@operation
def _airy_zero[F: fp](k: F, kind: F) -> F:
    """The k-th zero of Ai (kind 0), Ai' (kind 1), Bi (kind 2) or Bi' (kind 3): McMahon's start, then twelve Newton
    steps."""
    x = _airy_guess(k, kind)
    for _ in range(12):
        ai, aip, bi, bip = airy(x)
        value = ai if kind < 0.5 else aip if kind < 1.5 else bi if kind < 2.5 else bip
        slope = aip if kind < 0.5 else x * ai if kind < 1.5 else bip if kind < 2.5 else x * bi
        x = x - value / slope
    return x


@operation
def _airy_zero_row[F: fp](k: F, first: F) -> tuple[F, F, F, F]:
    """One row of scipy's ai_zeros (first = 0) or bi_zeros (first = 2): the k-th zero z of the function, the k-th
    zero zp of its derivative, the function at zp, and the derivative at z."""
    z = _airy_zero(k, first)
    zp = _airy_zero(k, first + 1.0)
    ai_zp, _, bi_zp, _ = airy(zp)
    _, aip_z, _, bip_z = airy(z)
    is_ai = first < 0.5
    return z, zp, ai_zp if is_ai else bi_zp, aip_z if is_ai else bip_z


@kernel
def _airy_zeros_nodes[F: fp](index: Vector[F], first: F) -> tuple[Vector[F], Vector[F], Vector[F], Vector[F]]:
    z_out = empty_like(index)
    zp_out = empty_like(index)
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index):
        z, zp, value, slope = _airy_zero_row(index[i] + 1.0, first)
        z_out[i] = z
        zp_out[i] = zp
        value_out[i] = value
        slope_out[i] = slope
    return z_out, zp_out, value_out, slope_out


@kernel
def _angle_f64_lanes[D: f64](y: D, x: D) -> f64:
    """The angle of the point (x, y) in (-pi, pi], in f64, with no call and no branch; within 1.24 places."""
    up, along = math.abs(y), math.abs(x)
    big, mid = up > 2.414213562373095 * along, up > 0.66 * along
    below = up if big else up + along if mid else along
    w = (-along if big else up - along if mid else up) / below
    z = w * w
    top = math.fma(z, -8.750608600031904122785e-1, -1.615753718733365076637e1, z, -7.500855792314704667340e1)
    top = math.fma(top, z, -1.228866684490136173410e2, z, -6.485021904942025371773e1)
    low = math.fma(z + 2.485846490142306297962e1, z, 1.650270098316988542046e2, z, 4.328810604912902668951e2)
    low = math.fma(low, z, 4.853903996359136964868e2, z, 1.945506571482613964425e2)
    more = f64(6.123233995736765886130e-17) if big else f64(3.0616169978683829e-17) if mid else f64(0.0)
    base = f64(1.5707963267948966) if big else f64(0.7853981633974483) if mid else f64(0.0)
    turned = base + (math.fma(w * z, top / low, w) + more)
    back = (3.141592653589793 - turned) + 1.2246467991473532e-16
    return math.copysign(back if x < 0.0 else turned, y)


@operation
def _series_at[F: fp](x: F, c2: F, s: F, m: F, lam: F, start: F, odd: F) -> tuple[F, F]:
    """The series sum a_k x^k and its derivative sum k a_k x^(k-1) over 360 terms of one parity chain: the even chain
    (odd = 0) starts at a_0 = start, the odd chain (odd = 1) starts at a_1 = start."""
    x2 = x * x
    x_safe = x * 0.0 + 1.0 if x == 0.0 else x
    value = x * 0.0
    slope = x * 0.0
    a_k = start
    a_km2 = x * 0.0
    a_km4 = x * 0.0
    power = x * 0.0 + (1.0 - odd) + odd * x
    for j in range(180):
        kf = 2.0 * (x * 0.0 + j) + odd
        value = value + a_k * power
        slope = slope + kf * a_k * power / x_safe
        a_next = -(
            (lam - m * m - 2.0 * kf * kf) * a_k + ((kf - 2.0) * (kf - 1.0) - lam - s * c2) * a_km2 + s * c2 * a_km4
        ) / ((kf + 2.0) * (kf + 1.0))
        a_km4 = a_km2
        a_km2 = a_k
        a_k = a_next
        power = power * x2
    slope = odd * start if x == 0.0 else slope
    return value, slope


@operation
def _angular_at[F: fp](x: F, c2: F, s: F, m: F, lam: F, a_even: F, a_odd: F) -> tuple[F, F]:
    """The angular function and its derivative at x for the characteristic value lam: the even chain from a_even and
    the odd chain from a_odd (one of them is zero, from the parity of n - m)."""
    even_value, even_slope = _series_at(x, c2, s, m, lam, a_even, x * 0.0)
    odd_value, odd_slope = _series_at(x, c2, s, m, lam, a_odd, x * 0.0 + 1.0)
    return even_value + odd_value, even_slope + odd_slope


ANG_LIMITS: dict[type, tuple[int, int]] = {np.float64: (20, 8), np.float32: (8, 4)}


@kernel
def _angular_nodes[F: fp](
    x: Vector[F],
    c: Vector[F],
    k0: F,
    index: F,
    m: F,
    s: F,
    a_even: F,
    a_odd: F,
    invalid: F,
) -> tuple[Vector[F], Vector[F]]:
    value_out = empty_like(x)
    slope_out = empty_like(x)
    for i in items(x):
        c2 = c[i] * c[i]
        lam = _spheroidal_characteristic_value(c2, k0, index, m, s)
        value, slope = _angular_at(x[i], c2, s, m, lam, a_even, a_odd)
        outside = x[i] * 0.0 / (x[i] * 0.0)
        bad = (invalid > 0.5) or (math.abs(x[i]) > 0.9) or (math.abs(c[i]) > 10.0)
        value_out[i] = outside if bad else value
        slope_out[i] = outside if bad else slope
    return value_out, slope_out


def _angular(m, n, c, x, s, dtype, device):
    with device or Device.current():
        c_v, x_v = _broadcast(c, x, dtype=dtype)
        n_max, m_max = ANG_LIMITS[dtype]
        k0, index, m_f, s_f, a_even, a_odd, invalid = _scalars(m, n, s, dtype, n_max, m_max)
        return _angular_nodes(x_v, c_v, k0, index, m_f, s_f, a_even, a_odd, invalid)


@kernel
def _angular_cv_nodes[F: fp](
    x: Vector[F],
    c: Vector[F],
    cv: Vector[F],
    m: F,
    s: F,
    a_even: F,
    a_odd: F,
    invalid: F,
) -> tuple[Vector[F], Vector[F]]:
    value_out = empty_like(x)
    slope_out = empty_like(x)
    for i in items(x):
        c2 = c[i] * c[i]
        value, slope = _angular_at(x[i], c2, s, m, cv[i], a_even, a_odd)
        outside = x[i] * 0.0 / (x[i] * 0.0)
        bad = (invalid > 0.5) or (math.abs(x[i]) > 0.9) or (math.abs(c[i]) > 10.0)
        value_out[i] = outside if bad else value
        slope_out[i] = outside if bad else slope
    return value_out, slope_out


def _angular_given(m, n, c, cv, x, s, dtype, device):
    with device or Device.current():
        c_v, cv_v, x_v = _broadcast(c, cv, x, dtype=dtype)
        n_max, m_max = ANG_LIMITS[dtype]
        _, _, m_f, s_f, a_even, a_odd, invalid = _scalars(m, n, s, dtype, n_max, m_max)
        return _angular_cv_nodes(x_v, c_v, cv_v, m_f, s_f, a_even, a_odd, invalid)


@operation
def _assoc_legendre_nonnegative[F: fp](n: i32 | int, m: i32 | int, x: F, root: F) -> F:
    """P_n^m(x) for m >= 0, where root = (1 - x**2)**(1/2) is passed in so that an angle supplies its sine without the
    cancellation of 1 - cos**2: the diagonal (-1)**m (2m - 1)!! root**m, then the recurrence in n, (k - m) P_k = (2k -
    1) x P_(k-1) - (k + m - 1) P_(k-2)."""
    diagonal = x * 0.0 + 1.0
    odd = x * 0.0 + 1.0
    order = x * 0.0
    for _ in range(m):
        diagonal = diagonal * (-odd) * root
        odd = odd + 2.0
        order = order + 1.0
    previous = diagonal
    current = x * (2.0 * order + 1.0) * diagonal
    index = order + 2.0
    for _ in range(n - m - 1):
        following = (x * (2.0 * index - 1.0) * current - (index + order - 1.0) * previous) / (index - order)
        previous = current
        current = following
        index = index + 1.0
    value = diagonal if n == m else current
    return x * 0.0 if m > n else value


@kernel
def _cycles[F: fp](x: F) -> F:
    """The fraction f of a cycle of x: x / (2 pi) = k + f with k the nearest integer, to about 1e-10 cycles."""
    ch = 0.15915493667125702
    cl = 6.420638316725915e-09
    q_hi = x * ch
    q_err = math.fma(x, ch, -q_hi) + x * cl
    k = math.floor(q_hi + 0.5)
    return (q_hi - k) + q_err


@kernel
def _hankel_pair[F: fp](x: F, m: F) -> tuple[F, F]:
    """J(m, x) and Y(m, x) for |m| at most 3/2 and x above 300, from the Hankel expansion H(m, x) = sqrt(2 / (pi x))
    exp(i omega) sum_k i**k a_k(m) / x**k, with omega = x - m pi / 2 - pi / 4 reduced through `_cycles` (so the
    phase carries only the rounding of the reduced angle) and a_k(m) = prod_j (4 m**2 - (2 j - 1)**2) / (k! 8**k), 20
    terms (the terms fall as k / (2 x) from the first)."""
    f = _cycles(x)
    phi = f * 6.2831854820251465 + f * -1.748455600074497e-07 - (m * 1.5707963267948966 + 0.7853981633974483)
    cs = math.cos(phi)
    sn = math.sin(phi)
    one = math.abs(math.copysign(1.0, x))
    ur = one
    ui = one * 0.0
    t = one
    a_re = one
    a_im = one * 0.0
    m2 = 4.0 * m * m
    for k in range(1, 21):
        t = t * (m2 - (2 * k - 1) * (2 * k - 1)) / (8 * k * x)
        ur, ui = -ui, ur
        a_re = a_re + ur * t
        a_im = a_im + ui * t
    w = math.sqrt(2.0 / (math.pi * x))
    return w * (a_re * cs - a_im * sn), w * (a_re * sn + a_im * cs)


@kernel
def _jy_large_nonneg[F: fp](nu: F, x: F) -> tuple[F, F]:
    """J(nu, x) and Y(nu, x) for nu at least 0 (at most 255.5) and x above 300."""
    nl = math.floor(nu + 0.5)
    mu = nu - nl
    ja, ya = _hankel_pair(x, mu)
    jb, yb = _hankel_pair(x, mu + 1.0)
    two_over_x = 2.0 / x
    for k in range(1, 256):
        c = (mu + k) * two_over_x
        j_next = c * jb - ja
        y_next = c * yb if math.abs(yb) == math.inf else c * yb - ya
        active = nl >= (k + 1)
        ja = jb if active else ja
        jb = j_next if active else jb
        ya = yb if active else ya
        yb = y_next if active else yb
    return jb if nl >= 1.0 else ja, yb if nl >= 1.0 else ya


@kernel
def _temme_gammas[F: fp](mu: F) -> tuple[F, F, F, F]:
    """gam1, gam2, 1 / Gamma(1 + mu) and 1 / Gamma(1 - mu) for |mu| at most 1/2, as Temme defines them: gam1 = (1 /
    Gamma(1 - mu) - 1 / Gamma(1 + mu)) / (2 mu) and gam2 = (1 / Gamma(1 - mu) + 1 / Gamma(1 + mu)) / 2."""
    m2 = mu * mu
    gam2 = math.poly(
        m2,
        (
            1.0,
            -0.65587807152025388108,
            0.1665386113822914895,
            -0.0096219715278769735621,
            -0.0011651675918590651121,
            0.00012805028238811618615,
            -1.2504934821426706573e-6,
            -2.0563384169776071035e-7,
            5.0020076444692229301e-9,
            1.0434267116911005105e-10,
            -3.6968056186422057082e-12,
        ),
    )
    gam1 = math.poly(
        m2,
        (
            -0.57721566490153286061,
            0.042002635034095235529,
            0.042197734555544336748,
            -0.0072189432466630995424,
            0.00021524167411495097282,
            0.000020134854780788238656,
            -1.1330272319816958824e-6,
            -6.1160951044814158179e-9,
            1.1812745704870201446e-9,
            -7.782263439905071254e-12,
        ),
    )
    gampl = math.poly(
        mu,
        (
            1.0,
            0.57721566490153286061,
            -0.65587807152025388108,
            -0.042002635034095235529,
            0.1665386113822914895,
            -0.042197734555544336748,
            -0.0096219715278769735621,
            0.0072189432466630995424,
            -0.0011651675918590651121,
            -0.00021524167411495097282,
            0.00012805028238811618615,
            -0.000020134854780788238656,
            -1.2504934821426706573e-6,
            1.1330272319816958824e-6,
            -2.0563384169776071035e-7,
            6.1160951044814158179e-9,
            5.0020076444692229301e-9,
            -1.1812745704870201446e-9,
            1.0434267116911005105e-10,
            7.782263439905071254e-12,
            -3.6968056186422057082e-12,
        ),
    )
    gammi = math.poly(
        mu,
        (
            1.0,
            -0.57721566490153286061,
            -0.65587807152025388108,
            0.042002635034095235529,
            0.1665386113822914895,
            0.042197734555544336748,
            -0.0096219715278769735621,
            -0.0072189432466630995424,
            -0.0011651675918590651121,
            0.00021524167411495097282,
            0.00012805028238811618615,
            0.000020134854780788238656,
            -1.2504934821426706573e-6,
            -1.1330272319816958824e-6,
            -2.0563384169776071035e-7,
            -6.1160951044814158179e-9,
            5.0020076444692229301e-9,
            1.1812745704870201446e-9,
            1.0434267116911005105e-10,
            -7.782263439905071254e-12,
            -3.6968056186422057082e-12,
        ),
    )
    return gam1, gam2, gampl, gammi


@kernel
def _hankel_ratio[F: fp](x: F, mu: F) -> tuple[F, F]:
    """p and q with p + i q = H'(mu, x) / H(mu, x) for |mu| at most 1/2 and x at least 2, where H is the Hankel
    function of the first kind: H'/H = i - 1/(2x) + h/x, with h from Steed's continued fraction CF2 for K'/K at
    z = -i x, the complex recurrence b = 2 (z + k), d = 1 / (b + a d), delh = (b d - 1) delh, h = sum delh, with
    a = -(1/4 - mu**2) - sum 2 (k - 1); 80 terms (float64 rounding by x = 2)."""
    one = math.abs(math.copysign(1.0, x))
    a1 = 0.25 - mu * mu
    a = -a1
    br = one * 2.0
    bi = -2.0 * x
    den = br * br + bi * bi
    dr = br / den
    di = -bi / den
    hr = dr
    hi = di
    er = dr
    ei = di
    for i in range(2, 82):
        a = a - 2 * (i - 1)
        br = br + 2.0
        denr = br + a * dr
        deni = bi + a * di
        den = denr * denr + deni * deni
        dr = denr / den
        di = -deni / den
        tr = br * dr - bi * di - 1.0
        ti = br * di + bi * dr
        er, ei = tr * er - ti * ei, tr * ei + ti * er
        hr = hr + er
        hi = hi + ei
    yr = a1 * hr / x
    yi = a1 * hi / x
    return yr - 0.5 / x, yi + 1.0


@kernel
def _temme_y[F: fp](x: F, mu: F) -> tuple[F, F]:
    """Y(mu, x) and Y(mu + 1, x) for |mu| at most 1/2 and 0 < x below 2, from Temme's series: with sigma = -ln(x / 2),
    f0 = (2 / pi) (pi mu / sin(pi mu)) (gam1 cosh(mu sigma) + gam2 sinh(mu sigma) sigma / (mu sigma)), p = e**(mu sigma)
    / (pi Gamma(1 + mu)), q = e**(-mu sigma) / (pi Gamma(1 - mu)), r = pi (mu pi / 2) (sin(mu pi / 2) / (mu pi / 2))**2,
    and the sums of f_k, p_k and q_k with the coefficients c_k = (-x**2 / 4)**k / k!: 20 terms, below float64 rounding
    by x = 2."""
    one = math.abs(math.copysign(1.0, x))
    gam1, gam2, gampl, gammi = _temme_gammas(mu)
    x2 = x * 0.5
    sigma = -math.log(x2)
    e = mu * sigma
    pimu = math.pi * mu
    fact = math.where(mu == 0.0, one, pimu / math.sin(pimu))
    fact2 = math.where(e == 0.0, one, math.sinh(e) / e)
    ff = (2.0 / math.pi) * fact * (gam1 * math.cosh(e) + gam2 * fact2 * sigma)
    ee = math.exp(e)
    p = ee / (gampl * math.pi)
    q = 1.0 / (ee * math.pi * gammi)
    pimu2 = 0.5 * pimu
    fact3 = math.where(mu == 0.0, one, math.sin(pimu2) / pimu2)
    r = math.pi * pimu2 * fact3 * fact3
    c = one
    dd = -x2 * x2
    s = ff + r * q
    s1 = p
    for i in range(1, 21):
        ff = (i * ff + p + q) / (i * i - mu * mu)
        c = c * dd / i
        p = p / (i - mu)
        q = q / (i + mu)
        dl = c * (ff + r * q)
        s = s + dl
        dl1 = c * p - i * dl
        s1 = s1 + dl1
    return -s, -s1 * (2.0 / x)


@kernel
def _order_chain[F: fp](x: F, mu: F, nl: F) -> tuple[F, F, F]:
    """The ratios r_mu = J(mu + 1) / J(mu) and r_top = J(mu + nl + 1) / J(mu + nl), and the sign of J(mu). The ratios
    come from the downward recurrence r(k - 1) = 1 / (2 k / x - r(k)), started at order mu + 420 from a 20-level
    continued fraction."""
    one = math.abs(math.copysign(1.0, x))
    two_over_x = 2.0 / x
    g = one * 0.0
    for i in range(20):
        g = 1.0 / ((mu + (420 - i)) * two_over_x - g)
    r = g
    r_top = one * 0.0
    sign = one
    for i in range(400):
        r = 1.0 / ((mu + (400 - i)) * two_over_x - r)
        r_top = math.where(nl == 399 - i, r, r_top)
        sign = sign * math.copysign(one, r)
    return r, r_top, sign


@kernel
def _jy_at_mu[F: fp](x: F, mu: F, r_mu: F, sign: F) -> tuple[F, F]:
    """Y(mu, x) and Y(mu + 1, x) for |mu| at most 1/2 and x above 0. Below x = 2 they are Temme's pair."""
    one = math.abs(math.copysign(1.0, x))
    w = (2.0 / math.pi) / x
    use_temme = x < 2.0
    xl = math.where(use_temme, x, one)
    ym_a, ym1_a = _temme_y(xl, mu)
    xh = math.where(use_temme, one * 2.0, x)
    p, q = _hankel_ratio(xh, mu)
    s = 1.0 / (p - mu / xh + r_mu)
    root = math.sqrt(1.0 + q * q * s * s)
    j_b = sign * math.sqrt(w * q) * math.abs(s) / root
    y_b = sign * math.copysign(one, s) * math.sqrt(w / q) / root
    yp_b = q * j_b + p * y_b
    ym1_b = (mu / xh) * y_b - yp_b
    ym = math.where(use_temme, ym_a, y_b)
    ym1 = math.where(use_temme, ym1_a, ym1_b)
    return ym, ym1


@kernel
def _jy_small_nonneg[F: fp](nu: F, x: F) -> tuple[F, F]:
    """J(nu, x) and Y(nu, x) for nu at least 0 and 0 < x at most 300 with nu at most 255.5. The order is split as nu =
    mu + nl."""
    nl = math.floor(nu + 0.5)
    mu = nu - nl
    r_mu, r_top, sign = _order_chain(x, mu, nl)
    ym, ym1 = _jy_at_mu(x, mu, r_mu, sign)
    two_over_x = 2.0 / x
    a = ym
    b = ym1
    for k in range(256):
        c = (mu + (k + 1)) * two_over_x
        nxt = math.where(math.abs(b) == math.inf, c * b, c * b - a)
        active = nl > k
        a = math.where(active, b, a)
        b = math.where(active, nxt, b)
    w = (2.0 / math.pi) / x
    j = math.where(math.abs(a) == math.inf, 0.0, w / (r_top * a - b))
    return j, a


@kernel
def _jy_nonneg[F: fp](nu: F, x: F) -> tuple[F, F]:
    """J(nu, x) and Y(nu, x) for nu at least 0 (at most 255.5) and any positive x: the chain and Temme route up to
    x = 300 (its x clamped at 300 where it is not selected), and the Hankel expansion with the forward recurrences
    beyond 300."""
    x_small = math.where(x > 300.0, math.abs(math.copysign(1.0, x)) * 300.0, x)
    j_small, y_small = _jy_small_nonneg(nu, x_small)
    j_large, y_large = _jy_large_nonneg(nu, x)
    return math.where(x > 300.0, j_large, j_small), math.where(x > 300.0, y_large, y_small)


@kernel
def _jy_debye_order[F: fp](nu: F, x: F) -> tuple[F, F]:
    """J(nu, x) and Y(nu, x) for nu above 255.5 and x at most nu / 2, by Debye's expansion where both are
    exponential."""
    z = x / nu
    s = math.sqrt(1.0 - z * z)
    xi = math.log((1.0 + s) / z) - s
    p = 1.0 / s
    u1 = (3.0 * p - 5.0 * p * p * p) / 24.0 / nu
    u2 = (81.0 * p * p - 462.0 * p * p * p * p + 385.0 * p * p * p * p * p * p) / 1152.0 / (nu * nu)
    j = math.exp(-nu * xi) * (1.0 + u1 + u2) / math.sqrt(2.0 * math.pi * nu * s)
    y = -math.exp(nu * xi) * (1.0 - u1 + u2) / math.sqrt(0.5 * math.pi * nu * s)
    return math.where(z <= 0.5, j, math.nan), math.where(z <= 0.5, y, math.nan)


@kernel
def _jy_real[F: fp](v: F, x: F) -> tuple[F, F]:
    """J(v, x) and Y(v, x) for any positive x."""
    one = math.abs(math.copysign(1.0, x))
    zero = one * 0.0
    a = math.abs(v)
    jr, yr = _jy_nonneg(a, x)
    jd, yd = _jy_debye_order(a, x)
    jp = math.where(a > 255.5, jd, jr)
    yp = math.where(a > 255.5, yd, yr)
    n = math.floor(a + 0.5)
    rem = a - n
    sgn = one - 2.0 * (n - 2.0 * math.floor(n * 0.5))
    sinp = sgn * math.sin(math.pi * rem)
    half = math.abs(rem) == 0.5
    cosp = sgn * math.cos(math.pi * rem)
    j_neg = math.where(half, zero, cosp * jp) - math.where(sinp == 0.0, zero, sinp * yp)
    y_neg = sinp * jp + math.where(half, zero, cosp * yp)
    negative = v < 0.0
    return math.where(negative, j_neg, jp), math.where(negative, y_neg, yp)


@kernel
def _jy_guarded[F: fp](v: F, x: F) -> tuple[F, F]:
    """J(v, x) and Y(v, x) with the domain and the special values."""
    one = math.abs(math.copysign(1.0, x))
    zero = one * 0.0
    nan = math.nan
    xa = math.abs(x)
    xin = math.where(xa > 0.0, xa, one)
    j, y = _jy_real(v, xin)
    isint = v == math.floor(v)
    sgn_v = one - 2.0 * (v - 2.0 * math.floor(v * 0.5))
    j_zero = math.where(v == 0.0, one, math.where(v > 0.0, zero, math.where(isint, sgn_v * zero, math.inf)))
    y_zero = math.where(isint, math.where(v < 0.0, sgn_v * -math.inf, -math.inf), -math.inf)
    j_finite = math.where(x > 0.0, j, math.where(x == 0.0, j_zero, math.where(isint, sgn_v * j, nan)))
    y_finite = math.where(x > 0.0, y, math.where(x == 0.0, y_zero, nan))
    j_out = math.where(x != x, nan, math.where(v != v, nan, math.where(x == math.inf, zero, j_finite)))
    y_out = math.where(x != x, nan, math.where(v != v, nan, math.where(x == math.inf, zero, y_finite)))
    return j_out, y_out


@Binary
@operation
def yv[F: fp](v: F, x: F) -> F:
    """The Bessel function of the second kind of real order v (scipy yv), for any positive x (the route of `jv`): -inf
    at zero (+inf at negative integer orders of odd magnitude, and a zero at the orders -(n + 1/2), the limit, where
    SciPy gives an infinity: owner, 2026-11-18), and above |v| = 255.5 at x up to |v| / 2 Debye's expansion, which is
    -inf where it leaves the float range (NaN beyond)."""
    one = math.abs(math.copysign(1.0, x))
    _, y = _jy_guarded(one * v, one * x)
    count = math.floor(0.0 - v)
    odd = count - 2.0 * math.floor(count * 0.5)
    half_order = (x == 0.0) and (v < 0.0) and (v - math.floor(v) == 0.5)
    return (1.0 - 2.0 * odd) * 0.0 if half_order else y


@operation
def _beta_edge[F: fp](a: F, x: F) -> F:
    """I_x(a, b) when one shape is zero and the other positive: with a = 0 it is zero at x = 0 and one above it, and
    with b = 0 it is zero below x = 1 and one at x = 1, the values scipy gives at those edges."""
    return math.where(x > 0.0, 1.0, 0.0) if a == 0.0 else math.where(x < 1.0, 0.0, 1.0)


@operation
def _beta_stirling_step[F: fp](y: F) -> F:
    """c(y) - c(y + 1) = (y + 1/2) log(1 + 1/y) - 1, the step of the Stirling remainder c. Above 1 it is the series
    atanh(w) / w - 1 in w = 1 / (2y + 1), whose terms are positive, so it has no cancellation; below 1 it is the
    difference itself."""
    w = 1.0 / (2.0 * y + 1.0)
    squared = w * w
    series = squared * math.poly(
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
        ),
    )
    direct = (y + 0.5) * math.log1p(1.0 / y) - 1.0
    return direct if y < 1.0 else series


@operation
def _beta_stirling[F: fp](z: F) -> F:
    """The Stirling remainder c(z) of log(gamma(z)) = (z - 1/2) log z - z + log(2 pi) / 2 + c(z), for z > 0, to the
    rounding of its own terms: z is shifted up by one until it reaches 10, adding each step of _beta_stirling_step,
    and the asymptotic series of _stirling_series takes the rest."""
    total = z * 0.0
    y = z
    for _ in range(10):
        below = y < 10.0
        step = _beta_stirling_step(y)
        total = total + (step if below else z * 0.0)
        y = y + 1.0 if below else y
    return total + _stirling_series(y)


@operation
def _beta_prefactor[F: fp](a: F, b: F, x: F) -> F:
    """x**a * (1 - x)**b / beta(a, b), with the same rearrangement: with s = a + b and d = x s - a, the exponent is
    a log1p(d / a) + b log1p(-d / b) + (log(a b / s) - log(2 pi)) / 2 + c(s) - c(a) - c(b), the Stirling remainders c
    through _beta_stirling."""
    total = a + b
    offset = x * total - a
    left = a * math.log1p(offset / a) if math.abs(offset) < 0.5 * a else a * math.log(x * total / a)
    right = b * math.log1p(-offset / b) if math.abs(offset) < 0.5 * b else b * math.log((1.0 - x) * total / b)
    constant = 0.5 * math.log(a * b / total) - 0.9189385332046727 + _beta_stirling(total) - _beta_stirling(a)
    exponent = left + (right + (constant - _beta_stirling(b)))
    return math.exp(exponent)


@operation
def _beta_fraction[F: fp](a: F, b: F, x: F) -> F:
    """The continued fraction 1 / (1 + d1 / (1 + d2 / (...))) of the regularized incomplete beta function, evaluated
    backward from a fixed depth of 400 pairs of terms."""
    index = a * 0.0 + 400.0
    tail = a * 0.0 + 1.0
    for _ in range(400):
        twice = 2.0 * index
        tail = 1.0 - (a + index) * (a + b + index) * x / ((a + twice) * (a + 1.0 + twice)) / tail
        tail = 1.0 + index * (b - index) * x / ((a - 1.0 + twice) * (a + twice)) / tail
        index = index - 1.0
    tail = 1.0 - (a + b) * x / (a + 1.0) / tail
    return 1.0 / tail


@operation
def _beta_lower[F: fp](a: F, b: F, x: F) -> F:
    """I_x(a, b) for x at most a / (a + b), where the continued fraction converges: the series below x = 1/2 and the
    fraction above it. Its value is a product, so it has no cancellation; the caller takes the mirror I_(1-x)(b, a)."""
    front = _beta_prefactor(a, b, x)
    total = (
        _beta_series(a, b, math.where(x < 0.5, x, 0.25))
        if x < 0.5
        else _beta_fraction(a, b, math.where(x < 0.5, 0.5, x))
    )
    return front * total / a


@operation
def _beta_series[F: fp](a: F, b: F, x: F) -> F:
    """The series sum over n of (a + b)_n / (a + 1)_n x**n, the hypergeometric 2F1(a + b, 1; a + 1; x), for
    0 <= x < 1/2: every term is positive, so the sum has no cancellation, and 400 fixed terms reach float64 precision
    there."""
    term = x * 0.0 + 1.0
    total = term
    index = x * 0.0
    for _ in range(400):
        term = term * x * (a + b + index) / (a + 1.0 + index)
        total = total + term
        index = index + 1.0
    return total


@kernel
def _exprel[F: fp](a: F) -> F:
    """(e**a - 1) / a: one at zero, infinity at positive infinity, and expm1(a) / a elsewhere; beyond 88, where expm1
    overflows, e**a / a is e**(a - 88) times e**88 / a, so no intermediate overflows."""
    return math.where(
        a == 0.0,
        1.0,
        math.where(
            a == math.inf,
            math.inf,
            math.exp(a - 88.0) * (1.6516362549940e38 / a) if a > 88.0 else math.expm1(a) / a,
        ),
    )


@kernel
def _box_transform[F: fp](log_x: F, lmbda: F) -> F:
    """(e**(lmbda * log_x) - 1) / lmbda for a nonzero lmbda of magnitude at least 1e-19: log_x times exprel of the
    product while that product is at most 88, the exact e**product / lmbda beyond it, and expm1 of the product over
    lmbda when log_x is infinite."""
    product = lmbda * log_x
    return (
        (
            math.copysign(math.exp(product - math.log(math.abs(lmbda))), lmbda)
            if product > 88.0
            else log_x * _exprel(product)
        )
        if math.isfinite(log_x) and math.isfinite(product)
        else math.expm1(product) / lmbda
    )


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
    return (1.0 + s * s * math.poly(s, (0.3, 0.14285714285714285, 0.375, 0.4090909090909091))) / math.sqrt(ave)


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
def _leading_power[F: fp](n: i32 | int, x: F) -> F:
    """The infinity of x**n at an infinite x: +inf for an even n, and x itself for an odd n."""
    return x * x * 1.0 if n % 2 == 0 else x * 1.0


@operation
def _past[F: fp](leading: F, value: F) -> F:
    """`value`, what a recurrence reached at a finite x, with a NaN replaced by the infinity on the side of
    `leading`."""
    return leading / 0.0 if value != value else value


@operation
def _zero_like[F: fp](x: F) -> F:
    """Zero for every x that is not NaN, and NaN for a NaN x; x * 0.0 would be a NaN at an infinity."""
    return math.where(x == x, 0.0, x * 1.0)


@operation
def _chebyshev[F: fp](n: i32 | int, x: F, kind: int) -> F:
    """The Chebyshev polynomial of degree n and of the first, second, third or fourth kind (T, U, V, W), `kind` 1 to 4:
    the degree 0 is 1, the degree 1 is x, 2 x, 2 x - 1 or 2 x + 1 by kind, and each next one is 2 x times the last
    minus the one before."""
    one = _zero_like(x) + 1.0
    previous = one
    current = x if kind == 1 else 2.0 * x if kind == 2 else 2.0 * x - 1.0 if kind == 3 else 2.0 * x + 1.0
    for _ in range(n - 1):
        following = 2.0 * x * current - previous
        previous = current
        current = following
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    reached = (infinite if x == x else current) if x - x != 0.0 else _past(infinite, current)
    return zero if n < 0 else zero + 1.0 if n == 0 else reached


def _checked_order(name: str, n: int) -> None:
    if n < 0:
        raise ValueError(f"{name} needs an order n >= 0, got n = {n}")


@kernel
def _debye_pair[F: fp](x: F, nu: F) -> tuple[F, F]:
    """I(nu, x) and K(nu, x) for large nu by Debye's uniform expansion at z = x / nu, with the first two correction
    terms of U(p) at p = 1 / sqrt(1 + z**2)."""
    z = x / nu
    root = math.sqrt(1.0 + z * z)
    t = 1.0 / root
    eta = root + math.log(z / (1.0 + root))
    u1 = (3.0 * t - 5.0 * t * t * t) / 24.0 / nu
    u2 = (81.0 * t * t - 462.0 * t * t * t * t + 385.0 * t * t * t * t * t * t) / 1152.0 / (nu * nu)
    i_value = math.exp(nu * eta) * (1.0 + u1 + u2) / math.sqrt(2.0 * math.pi * nu * root)
    k_value = math.sqrt(math.pi / (2.0 * nu)) * math.exp(-nu * eta) * (1.0 - u1 + u2) / math.sqrt(root)
    return i_value, k_value


@kernel
def _ei_tail_sum[F: fp](x: F) -> F:
    """1 + sum of k! / x**k over 20 terms: the asymptotic series of x e**-x Ei(x), for x above 40."""
    scale = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 21):
        scale = scale * k / x
        total = total + scale
    return total


@Folded
@operation
def conj[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """The complex conjugate of a real operand, which is the operand itself."""
    return x


@Folded
@operation
def deg2rad[F: fp](x: F) -> F:
    """Radians of x degrees: x times pi over 180, rounded once in x's type."""
    return x * 0.017453292519943295


@Folded
@operation
def rad2deg[F: fp](x: F) -> F:
    """Degrees of x radians: x times 180 over pi, rounded once in x's type."""
    return x * 57.29577951308232


@operation
def _erf_step[F: fp](x: F, a: F) -> F:
    """One Newton step from x toward erf(x) = a, for |a| up to one half, where erf resolves the step; a step that is
    not finite keeps x."""
    stepped = x - (math.erf(x) - a) / (1.1283791670955126 * math.exp(-x * x))
    return stepped if math.isfinite(stepped) else x


@operation
def _erfc_corrected[F: fp](t: F, splitter: float, error: float) -> F:
    """erfc(t / sqrt 2), with the rounding of its argument z = t * 0.7071067811865476 corrected where z exceeds one."""
    z = t * 0.7071067811865476
    erfc_z = math.erfc(z)
    scaled = splitter * t
    t_high = scaled - (scaled - t)
    t_low = t - t_high
    scaled_c = splitter * 0.7071067811865476
    c_high = scaled_c - (scaled_c - 0.7071067811865476)
    c_low = 0.7071067811865476 - c_high
    product_error = ((t_high * c_high - z) + t_high * c_low + t_low * c_high) + t_low * c_low
    d = product_error + t * error
    return erfc_z * (1.0 - (2.0 * z + 1.0 / z) * d) if z > 1.0 and erfc_z > 0.0 else erfc_z


LOW = 0.1

MID = 0.5923728813559322

SPREAD = 2.030981067125646

SCALED_TERMS = (
    0.49219197034835815,
    -0.07618086040019989,
    -0.003530084155499935,
    0.002813539234921336,
    -0.0005915741203352809,
    4.999374505132437e-05,
    1.3140614100848325e-05,
    -7.1763752202969044e-06,
    1.81485518169211e-06,
    -2.3570930807181867e-07,
    -2.789407638204011e-08,
)


@kernel
def _erfc_far[F: fp](z: F, e: F, u: F) -> F:
    """erfc of an f32, or of a tile of them, at least 0.921875 from its exact square z + e and its inverse u."""
    tail = math.exp(-z, method="precise") * (1.0 - e) * math.cheb((u - MID) * SPREAD, SCALED_TERMS) * u
    return math.where(u < LOW, 0.0, tail)


@operation
def _erfc_step[F: fp](x: F, c: F) -> F:
    """One Newton step from x >= 0 toward erfc(x) = c, taken on log(erfc), which converges from a poor estimate where a
    step on erfc does not; a step that is not finite keeps x."""
    erfc = math.erfc(x)
    stepped = x + (math.log(erfc) - math.log(c)) * erfc / (1.1283791670955126 * math.exp(-x * x))
    return stepped if math.isfinite(stepped) else x


def _settle_tolerance(dtype: type) -> float:
    """The relative width below which a secant step freezes: about a hundred machine epsilons of the dtype, far above
    the rounding of the values and close enough that the frozen zero is within the secant's own error."""
    return 100.0 * float(np.finfo(np.dtype(dtype).name).eps)


def launch_rule[**P, R](rule: Kernel[P, R], n: int, dtype: type, device: Device | None, *scalars: float) -> R:
    """Run a rule kernel on `device` (the default device when None) over the node index of length n, with the rule's
    scalar parameters converted to the same dtype."""
    if n < 1:
        raise ValueError(f"a quadrature rule needs at least one node, got n = {n}")
    arguments = (np.arange(n, dtype=dtype), *(dtype(value) for value in scalars))
    if device is None:
        return rule(*arguments)
    with device:
        return rule(*arguments)


@kernel
def _log_series(square: u64) -> u64:
    """1 + q/3 + q**2/5 + ... to the ninth power of q = `square` / 2**32, as a count of 2**-31."""
    one = square * 0 + 2147483648
    total = one // 19
    for index in range(1, 10):
        total = one // (19 - 2 * index) + ((total * square) >> 32)
    return total


@native(Apple, air={(U64, U64): "air.mul_hi.u.i64"})
@native(NV, nvvm={(U64, U64): "__nv_umul64hi"})
@operation
def umul64hi[U: u64](x: U, y: U) -> U:
    """The high 64 bits of the unsigned 128-bit product of x and y, as CUDA's __umul64hi, from 32-bit halves. Each
    partial product fits in 64 bits, and the middle sum is below 3 * 2**32."""
    x0 = x & 4294967295
    x1 = x >> 32
    y0 = y & 4294967295
    y1 = y >> 32
    p00 = x0 * y0
    p01 = x0 * y1
    p10 = x1 * y0
    p11 = x1 * y1
    middle = (p00 >> 32) + (p01 & 4294967295) + (p10 & 4294967295)
    return p11 + (p01 >> 32) + (p10 >> 32) + (middle >> 32)


@kernel
def _fixed_log2(centered: u64) -> tuple[u64, i32, u1]:
    """The base-two logarithm of v = `centered` / 2**62, for v in [sqrt(1/2), sqrt(2)): its size as an integer, the
    exponent of that integer's unit, and whether the logarithm is below zero."""
    one = centered * 0 + 4611686018427387904
    below = centered < one
    numerator = one - centered if below else centered - one
    lift = math.clz(math.max(numerator, one * 0 + 1)).to(i32)
    quotient = (numerator << lift.to(u64)) // ((centered + one) >> 32)
    plain = _shifted(quotient, -lift)
    factor = _log_series((plain * plain) >> 32)
    size = umul64hi((quotient >> 2) * factor, one * 0 + 6653256548922161246)
    return size, -(58 + lift), u1(below)


@operation
def _stirling_error[F: fp](z: F) -> F:
    """c(z) = log(gamma(z)) - ((z - 1/2) log z - z + log(2 pi) / 2), the Stirling remainder."""
    remainder = z * 0.0
    step = z * 0.0
    for _ in range(10):
        inverse = 1.0 / (2.0 * (z + step) + 1.0)
        squared = inverse * inverse
        remainder = remainder + squared * math.poly(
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
    return _stirling_series(z + 10.0) + remainder if z >= 1.0 else direct


@operation
def _gamma_prefactor[F: fp](a: F, x: F) -> F:
    """x**a * exp(-x) / gamma(a), with the cancelling logarithms rearranged: with d = x - a, the exponent is
    a log1p(d / a) - d + (log a - log(2 pi)) / 2 - c(a), so the large terms a log x and x never meet."""
    offset = x - a
    near = math.abs(offset) < 0.5 * a
    log_term = a * math.log1p(offset / a) if near else a * math.log(x / a)
    correction = 0.5 * math.log(a) - 0.9189385332046727 - _stirling_error(a) - offset
    return math.exp(log_term + correction)


@operation
def _gamma_fraction[F: fp](a: F, x: F) -> F:
    """The upper regularized gamma function by its continued fraction for x at or above a + 1, evaluated backward from a
    fixed depth of 60: the tail is a truncation, and the backward pass damps the rounding that the forward (modified
    Lentz) pass would accumulate over every term."""
    tail = x + 121.0 - a
    index = a * 0.0 + 60.0
    for _ in range(60):
        numerator = -index * (index - a)
        tail = x + 2.0 * index - 1.0 - a + numerator / tail
        index = index - 1.0
    return _gamma_prefactor(a, x) / tail


@operation
def _gamma_series[F: fp](a: F, x: F) -> F:
    """The lower regularized gamma function by its power series, for x below a + 1, with a fixed count of 200 terms: the
    terms fall below float64 rounding after about 100 steps at a = 100 and 150 at a = 200."""
    term = 1.0 / a
    total = term
    count = a * 0.0 + 1.0
    for _ in range(200):
        term = term * x / (a + count)
        total = total + term
        count = count + 1.0
    return _gamma_prefactor(a, x) * total


@Binary
@operation
def gammainc[F: fp](a: F, x: F) -> F:
    """The regularized lower incomplete gamma function P(a, x) = gamma(a, x) / gamma(a), in [0, 1]: a power series below
    x = a + 1 and one minus a continued fraction above it. A non-positive a gives NaN, except that a = 0 gives 1 for x >
    0."""
    near = x < a + 1.0
    lower = _gamma_series(a, x if near else a + 1.0)
    upper = 1.0 - _gamma_fraction(a, a + 2.0 if near else x)
    value = lower if near else upper
    value = math.where(x == 0.0, 0.0, value)
    value = math.where(x == math.inf, 1.0, value)
    return value if a > 0.0 else math.where(a == 0.0, math.where(x > 0.0, a * 0.0 + 1.0, math.nan), math.nan)


@operation
def _gamma_log_one_plus[F: fp](a: F) -> F:
    """log(gamma(1 + a)) for 0 <= a <= 1 to the accuracy of the operand: the sum 1 + a rounds, so its exact residual
    enters through psi at the rounded sum, and the fit of _loggamma_one_to_two carries the rounded sum."""
    total = 1.0 + a
    residual = a - (total - 1.0)
    return _loggamma_one_to_two(total) + residual * digamma(total)


@operation
def _gamma_small_complement[F: fp](a: F, x: F) -> F:
    """The upper regularized gamma function for 0 < a < 1 and x below a + 1, from Gamma(a, x) = Gamma(a) - gamma(a, x)
    with the terms 1 / a and x**a / a cancelled analytically: Q = -expm1(-w) - exp(-w) a T, where w = log(gamma(1 + a))
    - a log(x) and T = sum over k >= 1 of (-x)**k / (k!"""
    w = _gamma_log_one_plus(a) - a * math.log(x)
    count = a * 0.0 + 1.0
    power = a * 0.0 + 1.0
    factorial = a * 0.0 + 1.0
    total = a * 0.0
    for _ in range(30):
        power = power * (-x)
        factorial = factorial * count
        total = total + power / (factorial * (a + count))
        count = count + 1.0
    return -math.expm1(-w) - math.exp(-w) * a * total


@Binary
@operation
def gammaincc[F: fp](a: F, x: F) -> F:
    """The regularized upper incomplete gamma function Q(a, x) = 1 - P(a, x), in [0, 1]: the continued fraction above x
    = a + 1, and below it the analytic bracket for a below 1 (where Q is small) or one minus the series."""
    near = x < a + 1.0
    below = x if near else a + 1.0
    small = _gamma_small_complement(a if a < 1.0 else a * 0.0 + 0.5, below)
    large = 1.0 - _gamma_series(a, below)
    lower = small if a < 1.0 else large
    upper = _gamma_fraction(a, a + 2.0 if near else x)
    value = lower if near else upper
    value = math.where(x == 0.0, 1.0, value)
    value = math.where(x == math.inf, 0.0, value)
    return value if a > 0.0 else math.where(a == 0.0, math.where(x > 0.0, a * 0.0, math.nan), math.nan)


@operation
def _gamma_invert[F: fp](a: F, y: F, lower: F) -> F:
    """The x with P(a, x) = y when `lower` is 1, or Q(a, x) = y when it is 0. The tail of the smaller of y and 1 - y is
    the one solved: 1 - y is exact from 0.5 up, and the function is flat near 1, where the large tail sits."""
    small = y < 0.5
    target = y if small else 1.0 - y
    tail = lower if small else 1.0 - lower
    low = target * 0.0 - 745.0
    high = target * 0.0 + 700.0
    for _ in range(64):
        middle = (low + high) * 0.5
        x = math.exp(middle)
        mass = gammainc(a, x) if tail > 0.5 else gammaincc(a, x)
        below = mass < target if tail > 0.5 else mass > target
        low = middle if below else low
        high = high if below else middle
    x = math.exp((low + high) * 0.5)
    for _ in range(2):
        mass = gammainc(a, x) if tail > 0.5 else gammaincc(a, x)
        density = math.exp((a - 1.0) * math.log(x) - x - gammaln(a))
        x = x - (2.0 * tail - 1.0) * (mass - target) / density if x > 0.0 else x
    return x


@operation
def _laguerre_next[F: fp](k: F, alpha: F, x: F, current: F, previous: F) -> F:
    """The orthonormal generalized Laguerre recurrence
    p_(k+1) = ((2k + alpha + 1 - x) p_k - sqrt(k (k + alpha)) p_(k-1)) / sqrt((k + 1)(k + alpha + 1)), the orthonormal
    form of (k + 1) L_(k+1) = (2k + alpha + 1 - x) L_k
    - (k + alpha) L_(k-1)."""
    return (((2.0 * k + alpha + 1.0) - x) * current - math.sqrt(k * (k + alpha)) * previous) / math.sqrt(
        (k + 1.0) * (k + alpha + 1.0)
    )


@operation
def _laguerre_start[F: fp](alpha: F, x: F) -> F:
    """The orthonormal start p_0 = 1 / sqrt(Gamma(alpha + 1)) for the weight x**alpha e**(-x)."""
    return x * 0.0 + 1.0 / math.sqrt(math.gamma(alpha + 1.0))


@operation
def _sign_change[F: fp](before: F, after: F) -> F:
    """1 where the sign flips between two consecutive values of a Sturm sequence (negative against non-negative), else
    0."""
    flipped = ((before < 0.0) and (after >= 0.0)) or ((before >= 0.0) and (after < 0.0))
    return before * 0.0 + 1.0 if flipped else before * 0.0


@operation
def _laguerre_weight[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The Gauss-Laguerre weight 1 / sum over k < n of p_k(x)**2, Christoffel's formula for the orthonormal functions;
    the weights sum to Gamma(alpha + 1)."""
    previous = x * 0.0
    current = _laguerre_start(alpha, x)
    total = x * 0.0
    k = x * 0.0
    for _ in range(n):
        total = total + current * current
        following = _laguerre_next(k, alpha, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return 1.0 / total


@operation
def _laguerre_zeros_below[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The number of zeros of L_n^(alpha) less than x, as the sign changes along p_0(x), ..., p_n(x): a Sturm sequence
    for the orthogonal polynomials, since their three-term recurrence has positive off-diagonal coefficients."""
    previous = x * 0.0
    current = _laguerre_start(alpha, x)
    total = x * 0.0
    k = x * 0.0
    for _ in range(n):
        following = _laguerre_next(k, alpha, x, current, previous)
        total = total + _sign_change(current, following)
        previous = current
        current = following
        k = k + 1.0
    return total


@operation
def _laguerre_root[F: fp](n: i32 | int, alpha: F, nf: F, position: F) -> F:
    """The zero of L_n^(alpha) at the ascending position `position` (0 based), by bisection on the number of zeros above
    x (see _laguerre_zeros_above) on [0, 4n + 2 alpha + 2], which holds every zero: eighty halvings."""
    low = position * 0.0
    high = 4.0 * nf + 2.0 * alpha + 2.0
    for _ in range(80):
        middle = (low + high) * 0.5
        below = _laguerre_zeros_below(n, alpha, middle) <= position
        low = middle if below else low
        high = high if below else middle
    return (low + high) * 0.5


@kernel
def _genlaguerre_nodes[F: fp](index: Vector[F], alpha: F) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x = _laguerre_root(n, alpha, nf, index[i])
        x_out[i] = x
        w_out[i] = _laguerre_weight(n, alpha, x)
    return x_out, w_out


@operation
def _giles[F: fp](w: F, z: F) -> F:
    """z times Giles's polynomial of w = -log((1 - y)(1 + y)) for the inverse error function of y, with z = y: the
    central polynomial in w - 2.5 below w = 5, and the tail polynomial in sqrt(w) - 3 above it."""
    shifted = w - 2.5
    root = math.sqrt(w) - 3.0
    central = math.poly(
        shifted,
        (
            1.50140941,
            0.246640727,
            -0.00417768164,
            -0.00125372503,
            0.00021858087,
            -4.39150654e-06,
            -3.5233877e-06,
            3.43273939e-07,
            2.81022636e-08,
        ),
    )
    tail = math.poly(
        root,
        (
            2.83297682,
            1.00167406,
            0.00943887047,
            -0.0076224613,
            0.00573950773,
            -0.00367342844,
            0.00134934322,
            0.000100950558,
            -0.000200214257,
        ),
    )
    return (central if w < 5.0 else tail) * z


@kernel
def _half_centered[H: fp](x: H) -> tuple[i32, u64]:
    """A finite x above zero as a whole power of two and a significand in [sqrt(1/2), sqrt(2))."""
    unit = int(1.0 / x.dtype.eps)
    span = 16384 // unit - 1 + (10 if unit == 1024 else 7)
    size, field = _parts(x)
    wide = math.max(size.to(u64), size.to(u64) * 0 + 1)
    lead = 63 - math.clz(wide).to(i32)
    raised = wide << (62 - lead).to(u64)
    above = raised >= 6521908912666391106
    power = lead + field - span + (lead * 0 + 1 if above else lead * 0)
    return power, raised >> 1 if above else raised


@kernel
def _half_log_edges[H: fp](x: H, finite: H) -> H:
    """`finite` for a finite x above zero, and what a logarithm is elsewhere: minus infinity at a zero, x itself at
    plus infinity and at a NaN without a sign, and a NaN below zero."""
    word = math.bitcast(x, u16)
    nothing = (word & 0x7FFF) == 0
    outside = math.where(nothing, -math.inf, math.where(word < 0x8000, x, math.nan))
    return finite if word < 0x8000 and not nothing and _is_finite(x) else outside


@kernel
def _log_total(power: i32, size: u64, exponent: i32, below: u1) -> tuple[u64, i32, u1]:
    """`power` plus a logarithm of size `size` * 2**exponent, below zero where `below`: the size of the sum, the
    exponent of its unit, and whether the sum is below zero."""
    whole = math.abs(power).to(u64) << 40
    part = _shifted(size, exponent + 40)
    apart = (power < 0) != below
    joined = whole - part if apart else whole + part
    lone = power == 0
    negative = below if lone else u1(power < 0)
    return size if lone else joined, exponent if lone else exponent * 0 - 40, negative


@kernel
def _half_log2_scaled[H: fp](x: H, factor: u64) -> H:
    """The base-two logarithm of a half x times `factor` / 2**62, rounded once to nearest, on the integers of its
    bits."""
    power, centered = _half_centered(x)
    size, exponent, below = _fixed_log2(centered)
    total, place, negative = _log_total(power, size, exponent, below)
    lift = math.clz(math.max(total, total * 0 + 1)).to(i32) - 1
    scaled = umul64hi(_shifted(total, lift), factor)
    bits = _placed(x, math.max(scaled, scaled * 0 + 1), place - lift + 2, u1(0), u1(1))
    signed = bits | (bits * 0 + 0x8000 if negative else bits * 0)
    return _half_log_edges(x, x * 0.0 if scaled == 0 else math.bitcast(signed, x.dtype))


@operation
def _half_turn_remainder[F: fp](x: F) -> F:
    """x reduced modulo 180 into [-90, 90] degrees: x minus 180 times the nearest integer, exact near a multiple."""
    return x - 180.0 * math.floor(x / 180.0 + 0.5)


@operation
def _half_turn_sign[F: fp](x: F) -> F:
    """(-1) to the power of the nearest integer to x / 180: the sign that the removed half turns leave on sine and
    cosine."""
    count = math.floor(x / 180.0 + 0.5)
    odd = count - 2.0 * math.floor(count * 0.5) != 0.0
    return x * 0.0 - 1.0 if odd else x * 0.0 + 1.0


@operation
def _hermite_next[F: fp](k: F, x: F, current: F, previous: F) -> F:
    """The orthonormal Hermite recurrence p_(k+1) = (x p_k - sqrt(k / 2) p_(k-1)) / sqrt((k + 1) / 2), from
    p_(-1) = 0."""
    return (x * current - math.sqrt(k * 0.5) * previous) / math.sqrt((k + 1.0) * 0.5)


@operation
def _hermite_start[F: fp](x: F) -> F:
    """The orthonormal Hermite function p_0 = pi**(-1/4) of weight e**(-x**2): the start of the recurrence."""
    return x * 0.0 + 0.7511255444649425


@operation
def _hermite_christoffel[F: fp](n: i32 | int, x: F) -> F:
    """The Gauss-Hermite weight 1 / sum over k < n of p_k(x)**2, Christoffel's formula for the orthonormal functions."""
    previous = x * 0.0
    current = _hermite_start(x)
    k = x * 0.0
    total = x * 0.0
    for _ in range(n):
        total = total + current * current
        following = _hermite_next(k, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return 1.0 / total


@operation
def _restored[F: fp](value: F, scaled: F) -> F:
    """`value` times 2**scaled, the power of two a recurrence divided its terms by."""
    half = math.exp2(scaled * 0.5)
    return value if value == 0.0 else value * half * half


@operation
def _hermite[F: fp](n: i32 | int, x: F, scale: float) -> F:
    """The Hermite polynomial of degree n, the physicists' H_n for a `scale` of 2 and the probabilists' He_n for 1.

    P_0 = 1, P_1 = scale x, P_(k+1) = scale (x P_k - k P_(k-1))."""
    one = _zero_like(x) + 1.0
    previous = one
    current = scale * x
    index = one
    scaled = _zero_like(x)
    for _ in range(n - 1):
        following = scale * x * current - scale * index * previous
        large = math.abs(following) > 1.152921504606847e18
        previous = current * 8.673617379884035e-19 if large else current
        current = following * 8.673617379884035e-19 if large else following
        scaled = scaled + math.where(large, 60.0, 0.0)
        index = index + 1.0
    zero = _zero_like(x)
    reached = (_leading_power(n, x) if x == x else current) if x - x != 0.0 else _restored(current, scaled)
    return zero if n < 0 else zero + 1.0 if n == 0 else reached


@operation
def _hermite_p[F: fp](n: i32 | int, x: F) -> F:
    """The orthonormal Hermite function p_n(x) = H_n(x) / sqrt(2**n n! sqrt(pi)) of weight e**(-x**2)."""
    previous = x * 0.0
    current = _hermite_start(x)
    k = x * 0.0
    for _ in range(n):
        following = _hermite_next(k, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return current


@operation
def _hermite_root[F: fp](n: i32 | int, nf: F, position: F) -> F:
    """The zero of H_n at the ascending position `position` (0 based)."""
    last = nf - 1.0
    outer = position if position < last - position else last - position
    k = outer + 1.0
    c = (4.0 * k - 1.0) * 3.141592653589793 / (4.0 * nf + 2.0)
    phi = nf * 0.0 + 1.5707963267948966
    for _ in range(40):
        phi = phi - (phi - math.sin(2.0 * phi) * 0.5 - c) / (1.0 - math.cos(2.0 * phi))
    x = math.sqrt(2.0 * nf + 1.0) * math.cos(phi)
    slope_scale = math.sqrt(2.0 * nf)
    for _ in range(30):
        x = x - _hermite_p(n, x) / (slope_scale * _hermite_p(n - 1, x))
    return -x if 2.0 * position < last else x * 0.0 if 2.0 * position == last else x


@kernel
def _i0_series[F: fp](x: F) -> F:
    """I0(x) = sum of (x**2/4)**k / (k!)**2 over k, for 0 at most x at most 8, where every term is positive; 30 terms
    are below the last bit of double at 8. Each term is the last times x**2/4 over k**2, so no intermediate exceeds the
    peak term."""
    square = x * x
    residual = math.fma(x, x, -square) * 0.25
    quarter = square * 0.25
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    slope = x * 0.0
    for k in range(1, 30):
        slope = slope + term / k
        term = term * (quarter / (k * k))
        total = total + term
    return total + residual * slope


@kernel
def _i_scaled_asymptotic[F: fp](x: F, mu: F) -> F:
    """e**-x I_nu(x) for x above 88, with mu = 4 nu**2: (1 / sqrt(2 pi x)) times the sum over k of the k-th term of the
    expansion, whose ratio to the term before is ((2k-1)**2 - mu) / (8 k x), 25 terms."""
    term = x * 0.0 + 1.0
    total = x * 0.0 + 1.0
    for k in range(1, 26):
        term = term * (mu * -1.0 + (2 * k - 1) * (2 * k - 1)) / (8 * k) / x
        total = total + term
    return total / math.sqrt(x) / 2.5066282746310005


@kernel
def _i0e_chebyshev[F: fp](x: F) -> F:
    """e**-x I0(x) on (8, 88], from Cephes' i0.c: sqrt(x) e**-x I0(x) is a Chebyshev series in t = 16 / x - 1 on
    [-1, 1), with its 25 coefficients and the constant term halved; the series is divided by sqrt(x)."""
    return math.cheb(
        16.0 / x - 1.0,
        (
            0.4022452055070544,
            3.36911647825569408990e-3,
            6.88975834691682398426e-5,
            2.89137052083475648297e-6,
            2.04891858946906374183e-7,
            2.26666899049817806459e-8,
            3.39623202570838634515e-9,
            4.94060238822496958910e-10,
            1.18891471078464383424e-11,
            -3.14991652796324136454e-11,
            -1.32158118404477131188e-11,
            -1.79417853150680611778e-12,
            7.18012445138366623367e-13,
            3.85277838274214270114e-13,
            1.54008621752140982691e-14,
            -4.15056934728722208663e-14,
            -9.55484669882830764870e-15,
            3.81168066935262242075e-15,
            1.77256013305652638360e-15,
            -3.42548561967721913462e-16,
            -2.82762398051658348494e-16,
            3.46122286769746109310e-17,
            4.46562142029675999901e-17,
            -4.83050448594418207126e-18,
            -7.23318048787475395456e-18,
        ),
    ) / math.sqrt(x)


@kernel
def _i0e_above_8[F: fp](x: F) -> F:
    """e**-x I0(x) above 8: the Chebyshev fit up to 88, and the asymptotic expansion beyond, which is accurate to a few
    ulp from 88 up, where the fit's sum near t = -1 rounds to about a unit in float32 (|x| of 1e7)."""
    fit = _i0e_chebyshev(x)
    asymptotic = _i_scaled_asymptotic(x, x * 0.0)
    return fit if x <= 88.0 else asymptotic


@kernel
def _i1_series[F: fp](x: F) -> F:
    """I1(x) = (x / 2) sum of (x**2/4)**k / (k! (k+1)!) over k, for 0 at most x at most 8, where every term is positive;
    30 terms are below the last bit of double at 8."""
    square = x * x
    residual = math.fma(x, x, -square) * 0.25
    quarter = square * 0.25
    term = x * 0.5
    total = term
    slope = x * 0.0
    for k in range(1, 30):
        slope = slope + term / (k + 1)
        term = term * (quarter / (k * (k + 1)))
        total = total + term
    return total + residual * slope


@kernel
def _i1e_chebyshev[F: fp](x: F) -> F:
    """e**-x I1(x) on (8, 88], from Cephes' i1.c: sqrt(x) e**-x I1(x) is a Chebyshev series in t = 16 / x - 1 on
    [-1, 1), with its 25 coefficients and the constant term halved; the series is divided by sqrt(x)."""
    return math.cheb(
        16.0 / x - 1.0,
        (
            0.38928811750914005,
            -9.76109749136146840777e-3,
            -1.10588938762623716291e-4,
            -3.88256480887769039346e-6,
            -2.51223623787020892529e-7,
            -2.63146884688951950684e-8,
            -3.83538038596423702205e-9,
            -5.58974346219658380687e-10,
            -1.89749581235054123450e-11,
            3.25260358301548823856e-11,
            1.41258074366137813316e-11,
            2.03562854414708950722e-12,
            -7.19855177624590851209e-13,
            -4.08355111109219731823e-13,
            -2.10154184277266431302e-14,
            4.27244001671195135429e-14,
            1.04202769841288027642e-14,
            -3.81440307243700780478e-15,
            -1.88035477551078244854e-15,
            3.30820231092092828324e-16,
            2.96262899764595013876e-16,
            -3.20952592199342395980e-17,
            -4.65030536848935832153e-17,
            4.41434832307170791151e-18,
            7.51729631084210481353e-18,
        ),
    ) / math.sqrt(x)


@kernel
def _i1e_above_8[F: fp](x: F) -> F:
    """e**-x I1(x) above 8: the Chebyshev fit up to 88, and the asymptotic expansion beyond, which is accurate to a few
    ulp from 88 up, where the fit's sum near t = -1 rounds to about a unit in float32 (|x| of 1e7)."""
    fit = _i1e_chebyshev(x)
    asymptotic = _i_scaled_asymptotic(x, x * 0.0 + 4.0)
    return fit if x <= 88.0 else asymptotic


@operation
def betainc[F: fp](a: F, b: F, x: F) -> F:
    """The regularized incomplete beta function I_x(a, b), in [0, 1], for a, b >= 0 not both zero and 0 <= x <= 1; any
    other argument gives NaN."""
    near = x < a / (a + b)
    lower = _beta_lower(a, b, math.where(near, x, 0.25))
    upper = _beta_lower(b, a, math.where(near, 0.25, 1.0 - x))
    value = lower if near else 1.0 - upper
    value = _beta_edge(a, x) if (a == 0.0) or (b == 0.0) else value
    return math.where(
        (a >= 0.0) and (b >= 0.0) and ((a > 0.0) or (b > 0.0)) and (x >= 0.0) and (x <= 1.0), value, math.nan
    )


@operation
def betaincc[F: fp](a: F, b: F, x: F) -> F:
    """The complementary regularized incomplete beta function 1 - I_x(a, b), in [0, 1], with the same domain and
    zero-shape edges as betainc."""
    near = x < a / (a + b)
    lower = 1.0 - _beta_lower(a, b, math.where(near, x, 0.25))
    upper = _beta_lower(b, a, math.where(near, 0.25, 1.0 - x))
    value = lower if near else upper
    value = 1.0 - _beta_edge(a, x) if (a == 0.0) or (b == 0.0) else value
    return math.where(
        (a >= 0.0) and (b >= 0.0) and ((a > 0.0) or (b > 0.0)) and (x >= 0.0) and (x <= 1.0), value, math.nan
    )


@Binary
@operation
def betaln[F: fp](a: F, b: F) -> F:
    """log(beta(a, b)) for a > 0 and b > 0, and plus infinity when one operand is zero and neither is negative, as
    scipy's; any other argument gives NaN."""
    total = a + b
    left = (a - 0.5) * (math.log1p(-b / total) if b <= a else math.log(a / total))
    right = (b - 0.5) * (math.log1p(-a / total) if a <= b else math.log(b / total))
    constant = 0.9189385332046727 - 0.5 * math.log(total)
    value = left + right + constant + (_beta_stirling(a) + _beta_stirling(b) - _beta_stirling(total))
    value = 0.0 - math.log(b) if a == 1.0 else 0.0 - math.log(a) if b == 1.0 else value
    value = a * 0.0 + math.inf if (a == 0.0) or (b == 0.0) else value
    return math.where((a >= 0.0) and (b >= 0.0), value, math.nan)


@operation
def _invert_beta[F: fp](a: F, b: F, y: F, lower: F) -> F:
    """The x with I_x(a, b) = y when `lower` is 1, or betaincc(a, b, x) = y when it is 0, solved on the tail of the
    smaller of y and 1 - y as _gamma_invert."""
    small = y < 0.5
    target = y if small else 1.0 - y
    tail = lower if small else 1.0 - lower
    low = target * 0.0 - 745.0
    high = target * 0.0
    for _ in range(64):
        middle = (low + high) * 0.5
        x = math.exp(middle)
        mass = betainc(a, b, x) if tail > 0.5 else betaincc(a, b, x)
        below = mass < target if tail > 0.5 else mass > target
        low = middle if below else low
        high = high if below else middle
    x = math.exp((low + high) * 0.5)
    for _ in range(2):
        mass = betainc(a, b, x) if tail > 0.5 else betaincc(a, b, x)
        density = math.exp((a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x) - betaln(a, b))
        stepped = x - (2.0 * tail - 1.0) * (mass - target) / density
        x = math.clip(stepped, 0.0, 1.0) if x > 0.0 else x
    return x


@operation
def _is_integer[F: fp](x: F) -> F:
    return x * 0.0 + 1.0 if x == math.floor(x) else x * 0.0


@operation
def _jacobi[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """P_n^(alpha, beta)(x), the Jacobi polynomial, by the standard three-term recurrence from P_0 = 1 and
    P_1 = (alpha + 1) + (alpha + beta + 2)(x - 1) / 2."""
    zero = _zero_like(x)
    one = zero + 1.0
    previous = one
    current = (alpha + 1.0) + (alpha + beta + 2.0) * (x - 1.0) * 0.5
    index = one
    for _ in range(n - 1):
        total = 2.0 * index + alpha + beta
        leading = 2.0 * (index + 1.0) * (index + 1.0 + alpha + beta) * total
        middle = (total + 1.0) * ((total + 2.0) * total * x + alpha * alpha - beta * beta) * current
        trailing = 2.0 * (index + alpha) * (index + beta) * (total + 2.0) * previous
        following = (middle - trailing) / leading
        previous = current
        current = following
        index = index + 1.0
    return zero if n < 0 else one if n == 0 else current


@operation
def _jacobi_first[F: fp](alpha: F, beta: F, x: F) -> F:
    """P_1^(alpha, beta)(x) = (alpha + 1) + (alpha + beta + 2) (x - 1) / 2, after P_0 = 1."""
    return (alpha + 1.0) + (alpha + beta + 2.0) * (x - 1.0) * 0.5


@operation
def _jacobi_next[F: fp](m: F, alpha: F, beta: F, x: F, current: F, previous: F) -> F:
    """The standard three-term recurrence for P_m^(alpha, beta), from P_(m-1) = current and P_(m-2) = previous."""
    s = 2.0 * m + alpha + beta
    return (
        (s - 1.0) * (s * (s - 2.0) * x + alpha * alpha - beta * beta) * current
        - 2.0 * (m + alpha - 1.0) * (m + beta - 1.0) * s * previous
    ) / (2.0 * m * (m + alpha + beta) * (s - 2.0))


@operation
def _jacobi_zeros_above[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """The number of zeros of P_n^(alpha, beta) greater than x, as the sign changes along P_0(x), ..., P_n(x): every
    P_k is positive at x = 1, so the sign changes count the zeros between x and 1 (the Sturm property)."""
    previous = x * 0.0 + 1.0
    current = _jacobi_first(alpha, beta, x)
    total = _sign_change(previous, current)
    m = x * 0.0 + 2.0
    for _ in range(n - 1):
        following = _jacobi_next(m, alpha, beta, x, current, previous)
        total = total + _sign_change(current, following)
        previous = current
        current = following
        m = m + 1.0
    return total


@operation
def _jacobi_root[F: fp](n: i32 | int, alpha: F, beta: F, nf: F, position: F) -> F:
    """The zero of P_n^(alpha, beta) at the ascending position `position` (0 based), by bisection on [-1, 1] with the
    count of zeros above x (see _jacobi_zeros_above): eighty halvings."""
    low = position * 0.0 - 1.0
    high = position * 0.0 + 1.0
    for _ in range(80):
        middle = (low + high) * 0.5
        below = _jacobi_zeros_above(n, alpha, beta, middle) >= nf - position
        low = middle if below else low
        high = high if below else middle
    return (low + high) * 0.5


@operation
def _jacobi_values[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """P_n^(alpha, beta)(x), from P_0 = 1 and P_1 by the three-term recurrence."""
    previous = x * 0.0 + 1.0
    current = _jacobi_first(alpha, beta, x)
    m = x * 0.0 + 2.0
    for _ in range(n - 1):
        following = _jacobi_next(m, alpha, beta, x, current, previous)
        previous = current
        current = following
        m = m + 1.0
    return x * 0.0 + 1.0 if n == 0 else current


@operation
def _jacobi_weight[F: fp](n: i32 | int, alpha: F, beta: F, nf: F, x: F) -> F:
    """The Gauss-Jacobi weight 2**(alpha + beta + 1) Gamma(n + alpha + 1) Gamma(n + beta + 1)
    / (Gamma(n + alpha + beta + 1) n!) / ((1 - x**2) P_n'(x)**2), with
    (1 - x**2) P_n' = [n (alpha - beta - (2n + alpha + beta) x) P_n
    + 2 (n + alpha) (n + beta) P_(n-1)] / (2n + alpha + beta)."""
    p = _jacobi_values(n, alpha, beta, x)
    q = _jacobi_values(n - 1, alpha, beta, x)
    s = 2.0 * nf + alpha + beta
    numerator = nf * (alpha - beta - s * x) * p + 2.0 * (nf + alpha) * (nf + beta) * q
    prefactor = math.exp(
        (alpha + beta + 1.0) * 0.6931471805599453
        + math.gammaln(nf + alpha + 1.0)
        + math.gammaln(nf + beta + 1.0)
        - math.gammaln(nf + alpha + beta + 1.0)
        - math.gammaln(nf + 1.0)
    )
    return prefactor * s * s * (1.0 - x * x) / (numerator * numerator)


@kernel
def _jacobi_nodes[F: fp](index: Vector[F], alpha: F, beta: F) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x = _jacobi_root(n, alpha, beta, nf, index[i])
        x_out[i] = x
        w_out[i] = _jacobi_weight(n, alpha, beta, nf, x)
    return x_out, w_out


@kernel
def _k0_large_ratio[F: fp](w: F) -> F:
    """P(w) / Q(w) of Boost's K0 beyond 1 (same source), with w = 1 / x."""
    p = math.poly(
        w,
        (
            2.533141373155002416e-01,
            3.628342133984595192e00,
            1.868441889406606057e01,
            4.306243981063412784e01,
            4.424116209627428189e01,
            1.562095339356220468e01,
            -1.810138978229410898e00,
            -1.414237994269995877e00,
            -9.369168119754924625e-02,
        ),
    )
    q = math.poly(
        w,
        (
            1.0,
            1.494194694879908328e01,
            8.265296455388554217e01,
            2.162779506621866970e02,
            2.845145155184222157e02,
            1.851714491916334995e02,
            5.486540717439723515e01,
            6.118075837628957015e00,
            1.586261269326235053e-01,
        ),
    )
    return p / q


@kernel
def _k1_large_ratio[F: fp](w: F) -> F:
    """P(w) / Q(w) of Boost's K1 beyond 1 (same source), with w = 1 / x."""
    p = math.poly(
        w,
        (
            -1.97028041029226295e-01,
            -2.32408961548087617e00,
            -7.98269784507699938e00,
            -2.39968410774221632e00,
            3.28314043780858713e01,
            5.67713761158496058e01,
            3.30907788466509823e01,
            6.62582288933739787e00,
            3.08851840645286691e-01,
        ),
    )
    q = math.poly(
        w,
        (
            1.0,
            1.41811409298826118e01,
            7.35979466317556420e01,
            1.77821793937080859e02,
            2.11014501598705982e02,
            1.19425262951064454e02,
            2.88448064302447607e01,
            2.27912927104139732e00,
            2.50358186953478678e-02,
        ),
    )
    return p / q


@operation
def _laguerre[F: fp](n: i32 | int, x: F) -> F:
    """L_n(x), the Laguerre polynomial: L_0 = 1, L_1 = 1 - x, (k+1) L_(k+1) = (2k + 1 - x) L_k - k L_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = one - x
    index = one
    for _ in range(n - 1):
        following = ((2.0 * index + 1.0 - x) * current - index * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    infinite = _leading_power(n, -x)
    zero = _zero_like(x)
    reached = (infinite if x == x else current) if x - x != 0.0 else _past(infinite, current)
    return zero if n < 0 else zero + 1.0 if n == 0 else reached


def _lame_class(n: int, p: int) -> tuple[int, float, float, float, int]:
    """The index within its class, nu, e1, e2 and the degree m of P for the scipy order p of degree n (classes K, L,
    M, N in that order, each with the eigenvalues ascending)."""
    r = n // 2
    shift = n - 2 * r
    if p <= r + 1:
        return p - 1, shift / 2, 0.0, 0.0, r
    if p <= n + 1:
        return p - r - 2, (1 - shift) / 2, 0.5, 0.0, n - 1 - r
    if p <= 2 * n + 1 - r:
        return p - n - 2, (1 - shift) / 2, 0.0, 0.5, n - 1 - r
    return p - 2 * n - 2 + r, shift / 2, 0.5, 0.5, r - 1


def _lame_scalars(n: int, p: int, signs: tuple[int, int], n_max: int, dtype: type) -> tuple:
    """The scalars of the kernels for (n, p): nu, e1, e2, n (n + 1), m, the index, (-1)^m, the class sign and the flag
    that marks the call outside the validated degree or the order range."""
    if n < 0:
        raise ValueError(f"the ellipsoidal harmonics need a degree n >= 0, got n = {n}")
    index, nu, e1, e2, m = _lame_class(n, p) if 1 <= p <= 2 * n + 1 else (0, 0.0, 0.0, 0.0, 0)
    sign = (signs[0] if e1 else 1) * (signs[1] if e2 else 1)
    invalid = not (1 <= p <= 2 * n + 1 and n <= n_max)
    return tuple(
        dtype(v) for v in (nu, e1, e2, n * (n + 1), m, index, -1.0 if m % 2 else 1.0, sign, 1.0 if invalid else 0.0)
    )


@operation
def _lame_value[F: fp](s: F, h2: F, k2: F, nu: F, e1: F, e2: F, qq: F, m: F, a: F, sign: F, m_sign: F) -> F:
    """The Lamé function at s for the eigenvalue a: the backward sweep from e_m = 1 down to e_0, the coefficients
    accumulated by Horner in w = h2 - s^2, then the class prefactor psi, the sign and (-1)^m for the monic form."""
    w = h2 - s * s
    e_hi = s * 0.0
    e_lo = s * 0.0
    acc = s * 0.0
    for j in range(9):
        kf = s * 0.0 + (8 - j)
        e_lo = s * 0.0 + 1.0 if kf == m else e_lo
        acc = acc * w + e_lo
        a_below, _, _ = _row(kf - 1.0, h2, k2, nu, e1, e2, qq)
        _, b_k, _ = _row(kf, h2, k2, nu, e1, e2, qq)
        _, _, c_above = _row(kf + 1.0, h2, k2, nu, e1, e2, qq)
        active = (kf > 0.5) and (kf < m + 0.5)
        divisor = a_below if active else s * 0.0 + 1.0
        numerator = -((b_k + a) * e_lo + c_above * e_hi)
        e_new = numerator / divisor if active else s * 0.0
        e_hi = e_lo
        e_lo = e_new
    s_power = s if nu > 0.25 else s * 0.0 + 1.0
    root_h = math.sqrt(math.abs(s * s - h2)) if e1 > 0.25 else s * 0.0 + 1.0
    root_k = math.sqrt(math.abs(s * s - k2)) if e2 > 0.25 else s * 0.0 + 1.0
    return sign * s_power * root_h * root_k * m_sign * acc


@operation
def _legendre[F: fp](n: i32 | int, x: F) -> F:
    """P_n(x), the Legendre polynomial: P_0 = 1, P_1 = x, (k+1) P_(k+1) = (2k + 1) x P_k - k P_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = x
    index = one
    for _ in range(n - 1):
        following = ((2.0 * index + 1.0) * x * current - index * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    reached = (infinite if x == x else current) if x - x != 0.0 else _past(infinite, current)
    return zero if n < 0 else zero + 1.0 if n == 0 else reached


@operation
def _legendre_root[F: fp](n: i32 | int, nf: F, k: F) -> F:
    """The k-th ascending zero of P_n: Tricomi's guess -cos((k + 3/4) pi / (n + 1/2)), then eight Newton steps, each
    dividing P_n by its slope n (x P_n - P_(n-1)) / (x**2 - 1)."""
    x = -math.cos(3.141592653589793 * (k + 0.75) / (nf + 0.5))
    for _ in range(8):
        p = math.legendre(n, x)
        q = math.legendre(n - 1, x)
        x = x - p * (x * x - 1.0) / (nf * (x * p - q))
    return x


@operation
def _legendre_weight[F: fp](n: i32 | int, nf: F, x: F) -> F:
    """The Gauss weight 2 / ((1 - x**2) P_n'(x)**2) at the zero x of P_n, where
    P_n' = n (x P_n - P_(n-1)) / (x**2 - 1)."""
    p = math.legendre(n, x)
    q = math.legendre(n - 1, x)
    slope = nf * (x * p - q) / (x * x - 1.0)
    return 2.0 / ((1.0 - x * x) * slope * slope)


@kernel
def _length[F: fp](largest: F, total: F, plain: F) -> F:
    """The length of values from their largest size and their scaled squares."""
    return plain if largest == 0.0 else largest * math.sqrt(total)


@kernel
def _log1p_over[F: fp](lmbda: F, y: F) -> F:
    """log(1 + lmbda * y) / lmbda: y times log1p(u) / u for the product u = lmbda * y, y itself where u is zero (a
    subnormal product flushes), the fused base where u is at most -1/2, and log|lmbda| + log|y| when u overflows."""
    u = lmbda * y
    return (
        (
            y
            if u == 0.0
            else y * (math.log1p(u) / u)
            if math.isfinite(u)
            else (math.log(math.abs(lmbda)) + math.log(math.abs(y))) / lmbda
        )
        if u > -0.5
        else math.log(math.fma(lmbda, y, 1.0)) / lmbda
    )


@kernel
def _log_lanes[F: f32](x: F) -> f32:
    """The natural logarithm in f32 with no call and no branch, so a loop over it runs in SIMD lanes; within 0.77
    places of f32."""
    tiny = x < 1.1754943508222875e-38
    bits = math.bitcast(x * 8388608.0 if tiny else x, i32)
    part = math.bitcast((bits & 0x007FFFFF) | 0x3F800000, f32)
    big = part > 1.4142135623730951
    m = (part * 0.5 if big else part) - 1.0
    e = (((bits >> 23) & 0xFF) - math.where(tiny, 150, 127) + math.where(big, 1, 0)).to(f32)
    high = math.fma(m, 7.0376836292e-2, -1.1514610310e-1, m, 1.1676998740e-1, m, -1.2420140846e-1)
    middle = math.fma(high, m, 1.4249322787e-1, m, -1.6668057665e-1, m, 2.0000714765e-1)
    series = math.fma(middle, m, -2.4999993993e-1, m, 3.3333331174e-1) * m * m * m
    found = math.fma(e, 0.693359375, m + (math.fma(e, -2.12194440e-4, series) - 0.5 * m * m))
    return _log_edges(x, found)


@kernel
def _log_edges[F: f32](x: F, found: F) -> f32:
    """`found` for a finite x above zero, and the limit elsewhere: minus infinity at zero, x itself at plus infinity,
    a NaN below zero and for a NaN."""
    above = x if x > 3.4028234663852886e38 else found
    return above if x > 0.0 else math.where(x == 0.0, -math.inf, math.nan)


@kernel
def _nv_sin_cos(x: f32, quadrant: u32) -> f32:
    """The sine of a reduced `x`, or its cosine where bit 0 of `quadrant` is set, negated where bit 1 is."""
    square = x * x
    cosine = quadrant & 1 != 0
    eighth = f32(2.44331571e-5) if cosine else f32(-1.95152959e-4)
    sixth = f32(-1.38873163e-3) if cosine else f32(8.33216087e-3)
    fourth = f32(4.16666457e-2) if cosine else f32(-1.66666546e-1)
    second = f32(-0.5) if cosine else f32(0.0)
    inner = fma(eighth, square, sixth, square, fourth, square, second)
    value = fma(inner, square if cosine else x, f32(1.0) if cosine else x)
    return -value if quadrant & 2 != 0 else value


def _pcf_bounds(dtype: type) -> tuple:
    if dtype is np.float64:
        return dtype(6.5), dtype(16.0), dtype(-2.5), dtype(8.0)
    return dtype(5.0), dtype(12.0), dtype(0.0), dtype(8.0)


@operation
def _pcf_kummer[F: fp](v: F, x: F) -> F:
    """D_v(x) from the Kummer representation above."""
    half = v * 0.5
    z = x * x * 0.5
    even = 1.7724538509055159 * math.rgamma((1.0 - v) * 0.5) * math.hyp1f1(-half, x * 0.0 + 0.5, z)
    odd = 2.5066282746310002 * x * math.rgamma(-half) * math.hyp1f1((1.0 - v) * 0.5, x * 0.0 + 1.5, z)
    scale = math.exp(half * 0.6931471805599453) * math.exp(-z * 0.5)
    return scale * (even - odd)


@operation
def _pcf_asymptotic[F: fp](v: F, x: F) -> F:
    """D_v(x) for large x > 0 by the asymptotic series, forty terms; x must be positive for the power x^v."""
    z2 = 2.0 * x * x
    term = x * 0.0 + 1.0
    total = term
    for s in range(40):
        step = x * 0.0 + s
        term = term * (-(2.0 * step - v) * (2.0 * step + 1.0 - v)) / ((step + 1.0) * z2)
        total = total + term
    return math.exp(-x * x * 0.25) * math.exp(v * math.log(x)) * total


@operation
def _pcf_point[F: fp](v: F, x: F, x_switch: F) -> tuple[F, F]:
    """D_v(x) and D_v'(x): the Kummer form up to x_switch, the asymptotic series above it."""
    beyond = x > x_switch
    value = _pcf_asymptotic(v, x) if beyond else _pcf_kummer(v, x)
    next_value = _pcf_asymptotic(v + 1.0, x) if beyond else _pcf_kummer(v + 1.0, x)
    return value, x * 0.5 * value - next_value


@operation
def _periodic_at[F: fp](x: F, q: F, base: F, special: F, shift_sign: F, n: F, sine: F) -> tuple[F, F]:
    """The periodic function (sine = 0: cosine basis, sine = 1: sine basis) and its derivative with respect to x
    (radians) at x, for the eigenvalue of the family, from the two-sided recurrence matched at basis index n,
    normalised to the integral of pi over [0, 2 pi], with the dominant coefficient positive."""
    lam = _characteristic_value(q, base, special, shift_sign, n)
    shift = shift_sign * q
    root_two = 0.7071067811865476
    sqrt_two = 1.4142135623730951
    value_f = x * 0.0
    slope_f = x * 0.0
    norm_f = x * 0.0
    f_at_n = x * 0.0
    v_prev = x * 0.0
    v = x * 0.0 + 1.0
    for j in range(80):
        kf = x * 0.0 + j
        angle = (base + 2.0 * kf) * x
        basis = math.sin(angle) if sine > 0.5 else math.cos(angle)
        basis_slope = (base + 2.0 * kf) * math.cos(angle) if sine > 0.5 else -(base + 2.0 * kf) * math.sin(angle)
        inside = x * 0.0 + 1.0 if kf < n + 0.5 else x * 0.0
        constant_term = x * 0.0 + root_two if (kf < 0.5) and (special > 0.5) else x * 0.0 + 1.0
        value_f = value_f + inside * v * constant_term * basis
        slope_f = slope_f + inside * v * constant_term * basis_slope
        norm_f = norm_f + inside * v * v
        f_at_n = v if kf == n else f_at_n
        diagonal = (base + 2.0 * kf) * (base + 2.0 * kf) + (shift if kf < 0.5 else x * 0.0) - lam
        link_here = q * (x * 0.0 + sqrt_two if (kf < 0.5) and (special > 0.5) else x * 0.0 + 1.0)
        link_prev = q * (x * 0.0 + sqrt_two if (kf > 0.5) and (kf < 1.5) and (special > 0.5) else x * 0.0 + 1.0)
        advance = x * 0.0 + 1.0 if kf < n - 0.5 else x * 0.0
        v_next = -(diagonal * v + link_prev * v_prev) / link_here
        v_prev = v if advance > 0.5 else v_prev
        v = v_next if advance > 0.5 else v
        grown = math.abs(v) > 1e10
        rescale = x * 0.0 + 1e-10 if grown else x * 0.0 + 1.0
        v = v * rescale
        v_prev = v_prev * rescale
        value_f = value_f * rescale
        slope_f = slope_f * rescale
        norm_f = norm_f * rescale * rescale
        f_at_n = f_at_n * rescale
    value_b = x * 0.0
    slope_b = x * 0.0
    norm_b = x * 0.0
    b_at_n = x * 0.0
    v_next = x * 0.0
    v = x * 0.0 + 1.0
    for j in range(80):
        kb = x * 0.0 + (79 - j)
        angle = (base + 2.0 * kb) * x
        basis = math.sin(angle) if sine > 0.5 else math.cos(angle)
        basis_slope = (base + 2.0 * kb) * math.cos(angle) if sine > 0.5 else -(base + 2.0 * kb) * math.sin(angle)
        outside = x * 0.0 + 1.0 if kb > n + 0.5 else x * 0.0
        constant_term = x * 0.0 + root_two if (kb < 0.5) and (special > 0.5) else x * 0.0 + 1.0
        value_b = value_b + outside * v * constant_term * basis
        slope_b = slope_b + outside * v * constant_term * basis_slope
        norm_b = norm_b + outside * v * v
        b_at_n = v if kb == n else b_at_n
        diagonal = (base + 2.0 * kb) * (base + 2.0 * kb) + (shift if kb < 0.5 else x * 0.0) - lam
        link_here = q * (x * 0.0 + sqrt_two if (kb < 0.5) and (special > 0.5) else x * 0.0 + 1.0)
        link_prev = q * (x * 0.0 + sqrt_two if (kb > 0.5) and (kb < 1.5) and (special > 0.5) else x * 0.0 + 1.0)
        advance = x * 0.0 + 1.0 if kb > n + 0.5 else x * 0.0
        v_back = -(diagonal * v + link_here * v_next) / link_prev
        v_next = v if advance > 0.5 else v_next
        v = v_back if advance > 0.5 else v
        grown = math.abs(v) > 1e10
        rescale = x * 0.0 + 1e-10 if grown else x * 0.0 + 1.0
        v = v * rescale
        v_next = v_next * rescale
        value_b = value_b * rescale
        slope_b = slope_b * rescale
        norm_b = norm_b * rescale * rescale
        b_at_n = b_at_n * rescale
    ratio = f_at_n / (x * 0.0 + 1e-30 if b_at_n == 0.0 else b_at_n)
    value = value_f + ratio * value_b
    slope = slope_f + ratio * slope_b
    norm = norm_f + ratio * ratio * norm_b
    scale = (x * 0.0 - 1.0 if f_at_n < 0.0 else x * 0.0 + 1.0) / math.sqrt(norm)
    return value * scale, slope * scale


@kernel
def _periodic_nodes[F: fp](
    index: Vector[F],
    q: F,
    base: F,
    special: F,
    shift_sign: F,
    n: F,
    sine: F,
    q_max: F,
) -> tuple[Vector[F], Vector[F]]:
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index):
        value, slope = _periodic_at(index[i], q, base, special, shift_sign, n, sine)
        outside = index[i] * 0.0 / (index[i] * 0.0)
        invalid = math.abs(q) > q_max
        value_out[i] = outside if invalid else value
        slope_out[i] = outside if invalid else slope
    return value_out, slope_out


def _periodic(
    x, q: float, base: float, special: float, shift_sign: float, n: int, sine: float, m: int, dtype: type, device
):
    with device or Device.current():
        values = np.asarray(x, dtype=dtype)
        q_low, m_max = (0.1, 10) if dtype is np.float64 else (1.0, 8)
        q_max = 20.0 if (m <= m_max and q_low <= q <= 20.0) else -1.0
        scalars = (dtype(q), dtype(base), dtype(special), dtype(shift_sign), dtype(n), dtype(sine), dtype(q_max))
        return _periodic_nodes(values, *scalars)


@operation
def _pi_trig[F: fp](r: F) -> tuple[F, F, F, F]:
    """sin, cos, tan and cot of pi r / 180 for r in [-90, 90] degrees."""
    a = math.abs(r)
    near = a > 45.0
    v = (90.0 - a) / 180.0 if near else a / 180.0
    sine_v = math.sinpi(v)
    cosine_v = math.cospi(v)
    sign = r * 0.0 - 1.0 if r < 0.0 else r * 0.0 + 1.0
    sine = sign * (cosine_v if near else sine_v)
    cosine = sine_v if near else cosine_v
    tangent = sign * (cosine_v / sine_v if near else sine_v / cosine_v)
    cotangent = sign * (sine_v / cosine_v if near else cosine_v / sine_v)
    return sine, cosine, tangent, cotangent


@operation
def _q_degree_pair[F: fp](k: F, x: F, count: int) -> tuple[F, F]:
    """Q_k(x) and Q_(k-1)(x) for the degree k (a float), by the recurrence (j + 1) Q_(j+1) = (2j + 1) x Q_j - j Q_(j-1),
    run for count steps and frozen once it reaches k."""
    previous = x * 0.0
    current = 0.5 * math.log((1.0 + x) / (1.0 - x))
    for j in range(count):
        step = x * 0.0 + j
        following = (2.0 * step + 1.0) * x * current - step * previous - (x * 0.0 + 1.0 if step < 0.5 else x * 0.0)
        following = following / (step + 1.0)
        advance = step < k
        previous = current if advance else previous
        current = following if advance else current
    return current, previous


@kernel
def _temme_pair[F: fp](x: F, mu: F) -> tuple[F, F]:
    """K(mu) and K(mu + 1), each times e**x, for 0 < x < 2 and |mu| at most 1/2, by Temme's series (Temme 1975; the
    layout of Numerical Recipes' bessik, written from the series)."""
    gam1, gam2, gampl, gammi = _temme_gammas(mu)
    one = x * 0.0 + 1.0
    pimu = math.pi * mu
    fact = one if mu == 0.0 else pimu / math.sin(pimu)
    d = -math.log(x * 0.5)
    e = mu * d
    e_lo = math.fma(mu, d, -e)
    fact2 = one if e == 0.0 else math.sinh(e) / e
    ff = fact * (gam1 * math.cosh(e) + gam2 * fact2 * d)
    ee = math.exp(e) * (one + e_lo)
    p = 0.5 * ee / gampl
    q = 0.5 / (ee * gammi)
    quarter = x * x * 0.25
    total = ff
    sum1 = p
    c = one
    for i in range(1, 26):
        ff = (i * ff + p + q) / (i * i - mu * mu)
        c = c * quarter / i
        p = p / (i - mu)
        q = q / (i + mu)
        total = total + c * ff
        sum1 = sum1 + c * (p - i * ff)
    scale = math.exp(x)
    return total * scale, sum1 * (2.0 / x) * scale


@kernel
def _steed_pair[F: fp](x: F, mu: F) -> tuple[F, F]:
    """K(mu) and K(mu + 1), each times e**x, for x at least 2 and |mu| at most 1/2, from Steed's continued fraction CF2
    (the method of Temme and Steed, in the layout of Numerical Recipes' bessik, written from the method)."""
    one = x * 0.0 + 1.0
    a1 = 0.25 - mu * mu
    b = (1.0 + x) * 2.0
    d = one / b
    h = d
    delh = d
    q1 = x * 0.0
    q2 = one
    q = a1
    c = a1
    a = -a1
    s = one + q * delh
    for i in range(2, 82):
        a = a - 2 * (i - 1)
        c = -a * c / i
        qnew = (q1 - b * q2) / a
        q1 = q2
        q2 = qnew
        q = q + c * qnew
        b = b + 2.0
        d = one / (b + a * d)
        delh = (b * d - one) * delh
        h = h + delh
        s = s + (q * delh if delh != 0.0 else one - one)
        big = math.abs(c) > 1073741824.0
        small = (math.abs(c) < 9.313225746154785e-10) & (c != 0.0)
        c = c * 9.313225746154785e-10 if big else c * 1073741824.0 if small else c
        q1 = q1 * 1073741824.0 if big else q1 * 9.313225746154785e-10 if small else q1
        q2 = q2 * 1073741824.0 if big else q2 * 9.313225746154785e-10 if small else q2
    h = a1 * h
    root = math.sqrt(math.pi * 0.5 / x)
    k_mu = root / s
    return k_mu, k_mu * (mu + x + 0.5 - h) / x


@kernel
def _asymptotic_pair[F: fp](x: F, mu: F) -> tuple[F, F]:
    """K(mu) and K(mu + 1), each times e**x, for x above 100 and |mu| at most 1/2, from the asymptotic series of K:
    sqrt(pi / (2 x)) times the sum of terms whose ratio is (4 nu**2 - (2k - 1)**2) / (8 k x), 12 terms."""
    one = x * 0.0 + 1.0
    m4 = mu * mu * 4.0
    m41 = (mu + 1.0) * (mu + 1.0) * 4.0
    t0 = one
    t1 = one
    s0 = one
    s1 = one
    for k in range(1, 13):
        t0 = t0 * (m4 - (2 * k - 1) * (2 * k - 1)) / (8 * k) / x
        t1 = t1 * (m41 - (2 * k - 1) * (2 * k - 1)) / (8 * k) / x
        s0 = s0 + t0
        s1 = s1 + t1
    root = math.sqrt(math.pi * 0.5 / x)
    return root * s0, root * s1


@kernel
def _scaled_k_pair[F: fp](x: F, v: F) -> tuple[F, F, F, F]:
    """The scaled K values S = K e**x at the orders nu = |v| and nu + 1, each as a mantissa and a power-of-two exponent,
    (m0, e0) and (m1, e1) with S = m 2**e."""
    order = math.abs(v)
    nl = math.floor(order + 0.5)
    mu = order - nl
    t0, t1 = _temme_pair(x, mu)
    c0, c1 = _steed_pair(x, mu)
    a0, a1 = _asymptotic_pair(x, mu)
    prev = t0 if x < 2.0 else c0 if x <= 100.0 else a0
    cur = t1 if x < 2.0 else c1 if x <= 100.0 else a1
    one = math.abs(math.copysign(1.0, x))
    s_max = math.abs(prev) if math.abs(prev) > math.abs(cur) else math.abs(cur)
    lg0 = math.floor(math.log2(s_max if s_max > 0.0 else one))
    lg0 = 120.0 * one if lg0 > 120.0 else -120.0 * one if lg0 < -120.0 else lg0
    seed_scale = math.ldexp(one, (-lg0).to(i32))
    prev = prev * seed_scale
    cur = cur * seed_scale
    expo = lg0
    m0 = prev if nl == 0.0 else cur
    m1 = cur
    e0 = expo
    e1 = expo
    for k in range(1, 257):
        nxt = prev + (mu + k) * 2.0 / x * cur
        big = math.abs(nxt) > 1024.0
        lg = math.floor(math.log2(math.abs(nxt) if big else one))
        lg = 120.0 * one if lg > 120.0 else -120.0 * one if lg < -120.0 else lg
        scale = math.ldexp(one, (-lg).to(i32))
        nxt = nxt * scale
        cur = cur * scale
        expo = expo + lg
        m0 = nxt if nl == k + 1 else m0
        e0 = expo if nl == k + 1 else e0
        m1 = nxt if nl == k else m1
        e1 = expo if nl == k else e1
        prev = cur
        cur = nxt
    return m0, e0, m1, e1


@kernel
def _sin_f64_lanes[D: f64](x: D) -> f64:
    """The sine in f64 with no call and no branch, for SIMD lanes: within 0.89 places up to a size of 1e6."""
    sine, _ = _sin_cos_f64_lanes(x)
    return sine


@kernel
def _sin_lanes[F: f32](x: F) -> f32:
    """The sine in f32 with no call and no branch, so a loop over it runs in SIMD lanes, for a size up to 2**18."""
    sine, _ = _sin_cos_lanes(x)
    return sine


@kernel
def _sin_wide[F: f32](x: F) -> f32:
    """The sine of an f32 with no call and no branch, reduced in f64: within 0.53 places of f32 up to a size of 1e15."""
    sine, _ = _sin_cos_wide(x)
    return sine.to(f32)


@kernel
def _sinh_cosh_f64_lanes[D: f64](x: D) -> tuple[f64, f64]:
    """The hyperbolic sine and cosine in f64 with no call and no branch, from one exponential, up to a size of 700."""
    up = _exp_f64_lanes(math.abs(x))
    down = 1.0 / up
    s = x * x
    a = math.fma(s, 2.8114572543455206e-15, 7.647163731819816e-13, s, 1.6059043836821613e-10)
    b = math.fma(a, s, 2.505210838544172e-08, s, 2.7557319223985893e-06, s, 0.0001984126984126984)
    near = math.fma(x * s, math.fma(b, s, 0.008333333333333333, s, 0.16666666666666666), x)
    far = math.copysign(0.5 * (up - down), x)
    return near if math.abs(x) < 1.0 else far, 0.5 * (up + down)


@kernel
def _sinh_cosh_wide[F: f32](x: F) -> tuple[f64, f64]:
    """The hyperbolic sine and cosine of an f32, in f64, with no call and no branch, for a size up to 700."""
    d = x.to(f64)
    up = _exp_double(math.abs(d))
    down = 1.0 / up
    s = d * d
    low = math.fma(s, 2.7557319223985893e-06, 0.0001984126984126984, s, 0.008333333333333333)
    near = math.fma(d * s, math.fma(low, s, 0.16666666666666666), d)
    far = math.copysign(0.5 * (up - down), d)
    return near if math.abs(d) < 0.3 else far, 0.5 * (up + down)


@operation
def _zeta_shifted[F: fp](s: F, q: F) -> F:
    """Hurwitz zeta for s > 1 and q > 0 by Euler-Maclaurin: nine explicit terms, the integral and boundary terms at
    q + 9, and six Bernoulli corrections (B2 to B12)."""
    total = q * 0.0
    count = q * 0.0
    for _ in range(9):
        total = total + math.exp(-s * math.log(q + count))
        count = count + 1.0
    base = q + 9.0
    log_base = math.log(base)
    weight = math.exp(-s * log_base)
    inverse = 1.0 / base
    squared = inverse * inverse
    rising = s
    scale = weight * inverse
    tail = 0.08333333333333333 * rising * scale
    rising = rising * (s + 1.0) * (s + 2.0)
    scale = scale * squared
    tail = tail - 0.001388888888888889 * rising * scale
    rising = rising * (s + 3.0) * (s + 4.0)
    scale = scale * squared
    tail = tail + 0.0000330687830687831 * rising * scale
    rising = rising * (s + 5.0) * (s + 6.0)
    scale = scale * squared
    tail = tail - 8.267195767195767e-7 * rising * scale
    rising = rising * (s + 7.0) * (s + 8.0)
    scale = scale * squared
    tail = tail + 2.08767569878681e-8 * rising * scale
    rising = rising * (s + 9.0) * (s + 10.0)
    scale = scale * squared
    tail = tail - 5.28419e-10 * rising * scale
    return total + math.exp((1.0 - s) * log_base) / (s - 1.0) + weight * 0.5 + tail


@operation
def agm[F: fp](a: F, b: F) -> F:
    """The arithmetic-geometric mean of a and b, for a >= 0 and b >= 0: the common limit of the means and geometric
    means, computed by ten fixed rounds of the iteration (quadratic convergence: exact to float precision for a ratio
    below 1e6); a zero operand gives zero, or NaN with an infinite partner as scipy's, and any negative operand gives
    NaN."""
    first = a
    second = b
    for _ in range(10):
        mean = (first + second) * 0.5
        root = math.sqrt(first * second)
        first = mean
        second = root
    value = a * b * 0.0 if (a == 0.0) or (b == 0.0) else first
    return math.where((a >= 0.0) and (b >= 0.0), value, math.nan)


@operation
def airy_ai[F: fp](x: F) -> F:
    """The Airy function Ai(x) (torch airy_ai), the first component of `airy`."""
    ai, _, _, _ = _airy_unscaled(x)
    return ai


@operation
def airye[F: fp](x: F) -> tuple[F, F, F, F]:
    """The exponentially scaled Airy functions (Ai e**zeta, Ai' e**zeta, Bi e**-zeta, Bi' e**-zeta) with zeta = 2/3
    x**1.5 for x at least 0, and the unscaled values for x below 0 (scipy airye)."""
    return _airy_scaled(x)


@kernel
def amax[E: Ordered](x: Tile[E], axis=-1, keepdims=False) -> Tile[E] | E:
    """NumPy's `amax`: the largest lane of a tile over `axis`. `math.max` is the elementwise maximum of operands."""
    return x.max(axis=axis, keepdims=keepdims)


@kernel
def amin[E: Ordered](x: Tile[E], axis=-1, keepdims=False) -> Tile[E] | E:
    """NumPy's `amin`: the smallest lane of a tile over `axis`. `math.min` is the elementwise minimum of operands."""
    return x.min(axis=axis, keepdims=keepdims)


@operation
def _genlaguerre[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """L_n^(alpha)(x), the generalized Laguerre polynomial: L_0 = 1, L_1 = 1 + alpha - x,
    (k+1) L_(k+1) = (2k + 1 + alpha - x) L_k - (k + alpha) L_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = one + alpha - x
    index = one
    for _ in range(n - 1):
        following = ((2.0 * index + 1.0 + alpha - x) * current - (index + alpha) * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    infinite = _leading_power(n, -x)
    zero = _zero_like(x)
    reached = (infinite if x == x else current) if x - x != 0.0 else current
    return zero if n < 0 else zero + 1.0 if n == 0 else reached


@operation
def genlaguerre[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The generalized Laguerre polynomial L_n^(alpha)(x); scipy's eval_genlaguerre(n, alpha, x)."""
    return _genlaguerre(n, alpha, x)


@operation
def assoc_laguerre[F: fp](x: F, n: i32 | int, k: F) -> F:
    """The associated Laguerre polynomial L_n^(k)(x), as scipy.special.assoc_laguerre: genlaguerre with alpha = k, in
    scipy's argument order. Measured against scipy on n <= 5 and x in [-2, 6]: relative 1.5e-6 in float32."""
    return genlaguerre(n, k, x)


@operation
def assoc_legendre_p[F: fp](n: i32 | int, m: i32 | int, x: F) -> F:
    """The associated Legendre function P_n^m(x) with the Condon-Shortley phase, as scipy.special.assoc_legendre_p: zero
    for |m| > n; a negative order gives (-1)**|m| (n - |m|)! / (n + |m|)! times P_n^|m|, scipy's convention; NaN outside
    [-1, 1]."""
    count = x * 0.0
    for _ in range(n):
        count = count + 1.0
    order = x * 0.0
    for _ in range(m):
        order = order + 1.0
    for _ in range(-m):
        order = order + 1.0
    odd = math.floor(order * 0.5) * 2.0 != order
    sign = x * 0.0 - 1.0 if odd else x * 0.0 + 1.0
    product = x * 0.0 + 1.0
    factor = count - order + 1.0
    for _ in range(-2 * m):
        product = product * factor
        factor = factor + 1.0
    ratio = 1.0 / product
    root = math.sqrt(1.0 - x * x)
    mirrored = sign * ratio * _assoc_legendre_nonnegative(n, -m, x, root)
    value = mirrored if m < 0 else _assoc_legendre_nonnegative(n, m, x, root)
    return x * 0.0 if order > count else value


@operation
def bdtr[F: fp](k: F, n: F, p: F) -> F:
    """The binomial cumulative distribution: the probability of at most k successes in n trials of probability p, with
    k floored; NaN below k = 0, above n and for p outside [0, 1] (scipy bdtr), and one at k = n."""
    kf = math.floor(k)
    value = math.where(kf >= n, 1.0, math.betaincc(kf + 1.0, n - kf, p))
    return math.where((kf < 0.0) or (kf > n) or (p < 0.0) or (p > 1.0), math.nan, value)


@operation
def bdtrc[F: fp](k: F, n: F, p: F) -> F:
    """The binomial survival function, the probability of more than k successes, with k floored; one below k = 0, NaN
    above n and for p outside [0, 1] (scipy bdtrc), and zero at k = n."""
    kf = math.floor(k)
    value = math.where(kf < 0.0, 1.0, math.where(kf >= n, 0.0, math.betainc(kf + 1.0, n - kf, p)))
    return math.where((kf > n) or (p < 0.0) or (p > 1.0), math.nan, value)


@operation
def betainccinv[F: fp](a: F, b: F, y: F) -> F:
    """The x in [0, 1] with betaincc(a, b, x) = y, the inverse of betaincc in x, for a > 0, b > 0 and 0 <= y <= 1; any
    other argument gives NaN."""
    solved = _invert_beta(a, b, y, a * 0.0)
    value = y * 0.0 + 1.0 if y == 0.0 else y * 0.0 if y == 1.0 else solved
    return math.where((a > 0.0) and (b > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)


@operation
def betaincinv[F: fp](a: F, b: F, y: F) -> F:
    """The x in [0, 1] with I_x(a, b) = y, the inverse of betainc in x, for a > 0, b > 0 and 0 <= y <= 1; any other
    argument gives NaN. Solved by _invert_beta on the smaller of y and 1 - y, so a root of 1e-30 keeps its relative
    accuracy."""
    solved = _invert_beta(a, b, y, a * 0.0 + 1.0)
    value = y * 0.0 if y == 0.0 else y * 0.0 + 1.0 if y == 1.0 else solved
    return math.where((a > 0.0) and (b > 0.0) and (y >= 0.0) and (y <= 1.0), value, math.nan)


@operation
def binom[F: fp](n: F, k: F) -> F:
    """The binomial coefficient C(n, k) = gamma(n + 1) / (gamma(k + 1) gamma(n - k + 1)) for n >= 0 and an integer k:
    zero when k is negative or greater than n, and NaN for any other argument. Exp of gammaln differences."""
    value = math.exp(gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0))
    outside = (k < 0.0) or (k > n)
    return math.where((n >= 0.0) and (k == math.floor(k)), n * 0.0 if outside else value, math.nan)


@operation
def bitwise_count[S: Integer](x: S) -> u32:
    """The number of 1 bits of |x|, as NumPy's bitwise_count: a negative value counts as its magnitude does (-15
    has 4), where `popc` counts the bits of the two's complement pattern, as CUDA's __popc does (5 in 8 bits)."""
    return math.popc(math.abs(x))


@Binary
@operation
def boxcox[F: fp](x: F, lmbda: F) -> F:
    """The Box-Cox transform, (x**lmbda - 1) / lmbda, and log(x) where lmbda is below 1e-19 in magnitude, as scipy takes
    it; NaN for a negative x (scipy boxcox)."""
    return math.log(x) if math.abs(lmbda) < 1e-19 else _box_transform(math.log(x), lmbda)


@Binary
@operation
def boxcox1p[F: fp](x: F, lmbda: F) -> F:
    """The Box-Cox transform of 1 + x, ((1 + x)**lmbda - 1) / lmbda, and log1p(x) where lmbda is below 1e-19 in
    magnitude, as scipy takes it; NaN below x = -1 (scipy boxcox1p)."""
    return math.log1p(x) if math.abs(lmbda) < 1e-19 else _box_transform(math.log1p(x), lmbda)


@operation
def bswap16(x: u16) -> u16:
    """The two bytes of x in the other order."""
    return (x << 8) | (x >> 8)


@operation
def bswap32(x: u32) -> u32:
    """The four bytes of x in the other order."""
    return (x << 24) | ((x & 0xFF00) << 8) | ((x >> 8) & 0xFF00) | (x >> 24)


@operation
def bswap64(x: u64) -> u64:
    """The eight bytes of x in the other order: the two halves swapped, each with its bytes reversed."""
    low = bswap32((x & 0xFFFFFFFF).to(u32)).to(u64)
    high = bswap32((x >> 32).to(u32)).to(u64)
    return (low << 32) | high


@operation
def chdtr[F: fp](v: F, x: F) -> F:
    """The chi-square cumulative distribution with v degrees of freedom: the gamma CDF of shape v/2 at x/2, and NaN for
    a negative x (scipy chdtr)."""
    return math.where(x < 0.0, math.nan, math.gammainc(v * 0.5, x * 0.5))


@operation
def chdtrc[F: fp](v: F, x: F) -> F:
    """The chi-square survival function with v degrees of freedom, and NaN for a negative x (scipy chdtrc)."""
    return math.where(x < 0.0, math.nan, math.gammaincc(v * 0.5, x * 0.5))


@operation
def chebyc[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial C_n(x) = 2 T_n(x / 2), the scipy convention; scipy's eval_chebyc(n, x)."""
    return 2.0 * _chebyshev(n, x * 0.5, 1)


@operation
def chebys[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial S_n(x) = U_n(x / 2), the scipy convention; scipy's eval_chebys(n, x)."""
    return _chebyshev(n, x * 0.5, 2)


@operation
def chebyshev_polynomial_t[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_t: T_n(x), the operand first and the degree second, as torch takes them."""
    return _chebyshev(n, x, 1)


@operation
def chebyshev_polynomial_u[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_u: U_n(x), with torch's argument order."""
    return _chebyshev(n, x, 2)


@operation
def chebyshev_polynomial_v[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_v: V_n(x), the third kind, with torch's argument order."""
    return _chebyshev(n, x, 3)


@operation
def chebyshev_polynomial_w[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_w: W_n(x), the fourth kind, with torch's argument order."""
    return _chebyshev(n, x, 4)


@operation
def chebyt[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the first kind T_n(x); scipy's eval_chebyt(n, x)."""
    return _chebyshev(n, x, 1)


@operation
def chebyu[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the second kind U_n(x); scipy's eval_chebyu(n, x)."""
    return _chebyshev(n, x, 2)


@operation
def _comb_product[F: fp](n: F, k: F) -> F:
    """prod over j < k of (n - j) / (j + 1), the binomial coefficient C(n, k) for an integer k of at most 170."""
    value = n * 0.0 + 1.0
    index = n * 0.0
    for _ in range(170):
        take = index < k
        value = value * ((n - index) / (index + 1.0)) if take else value
        index = index + 1.0
    return value


@operation
def _comb[F: fp](top: F, k: F) -> F:
    """C(top, k) with scipy's zero rules: zero when top or k is negative or k exceeds top. An integer k of at most 170
    is the exact product; any other k uses exp of gammaln differences."""
    integer = (k == math.floor(k)) and (k <= 170.0)
    product = _comb_product(top, k)
    ratio = math.gamma(top + 1.0) / (math.gamma(k + 1.0) * math.gamma(top - k + 1.0))
    logarithmic = math.exp(math.gammaln(top + 1.0) - math.gammaln(k + 1.0) - math.gammaln(top - k + 1.0))
    value = product if integer else ratio if top <= 34.0 else logarithmic
    return top * 0.0 if (top < 0.0) or (k < 0.0) or (k > top) else value


@operation
def comb[F: fp](n: F, k: F, repetition=False) -> F:
    """The binomial coefficient C(n, k), as scipy.special.comb: zero when n or k is negative or k exceeds n, and the
    generalized value for a real n."""
    if repetition:
        top = n + k - 1.0
        integer = (k == math.floor(k)) and (k <= 170.0)
        signed = math.gamma(top + 1.0) / (math.gamma(k + 1.0) * math.gamma(top - k + 1.0))
        value = _comb_product(top, k) if integer else signed
        value = top * 0.0 if k < 0.0 else value
        empty = math.where((k == 0.0) and (top == -1.0), k * 0.0 + 1.0, math.nan)
        value = empty if top < 0.0 else value
    else:
        value = _comb(n, k)
    return value


@Unary
@operation
def cosdg[F: fp](x: F) -> F:
    """The cosine of x degrees: exact 1, 0 and -1 at multiples of 90 degrees; NaN and infinity give NaN."""
    _, cosine, _, _ = _pi_trig(_half_turn_remainder(x))
    return _half_turn_sign(x) * cosine


@Folded
@operation
def cosm1[F: fp](x: F) -> F:
    """cos(x) - 1 as -2 sin(x / 2)**2, so a small x keeps its digits. NaN and infinity give NaN."""
    s = math.sin(x * 0.5)
    return -2.0 * s * s


@Unary
@operation
def cotdg[F: fp](x: F) -> F:
    """The cotangent of x degrees: plus infinity at the multiples of 180 degrees, zero at odd multiples of 90 degrees;
    NaN and infinity give NaN."""
    _, _, _, cotangent = _pi_trig(_half_turn_remainder(x))
    return cotangent


@operation
def dawsn[F: fp](x: F) -> F:
    """Dawson's integral F(x) = exp(-x**2) integral of exp(t**2) from 0 to x, odd in x: the Maclaurin series sum of
    (-1)**n 2**n x**(2n+1) / (2n+1)!! below 0.5 in magnitude, and Rybicki's method above it, a thirteen-term sum of
    exponentials at nodes spaced 0.5 apart, with the node nearest to x removed by its exponent."""
    magnitude = math.abs(x)
    x2 = x * x
    series = x
    term = x
    index = x * 0.0 + 1.0
    for _ in range(13):
        term = term * (-2.0 * x2 / (2.0 * index + 1.0))
        series = series + term
        index = index + 1.0
    n0 = 2.0 * math.floor(2.0 * magnitude + 0.5)
    offset = magnitude - n0 * 0.25
    e1 = math.exp(0.5 * offset)
    e2 = e1 * e1
    d1 = n0 + 1.0
    d2 = d1 - 2.0
    total = x * 0.0
    index = x * 0.0
    for _ in range(13):
        weight = math.exp(-(2.0 * index + 1.0) * (2.0 * index + 1.0) * 0.0625)
        total = total + weight * (e1 / d1 + 1.0 / (d2 * e1))
        d1 = d1 + 2.0
        d2 = d2 - 2.0
        e1 = e1 * e2
        index = index + 1.0
    sign = x * 0.0 - 1.0 if x < 0.0 else x * 0.0 + 1.0
    rybicki = sign * 0.5641895835477563 * math.exp(-offset * offset) * total
    return series if magnitude < 0.5 else rybicki


@kernel
def _harm_nodes[F: fp](
    s: Vector[F],
    h2: Vector[F],
    k2: Vector[F],
    nu: F,
    e1: F,
    e2: F,
    qq: F,
    m: F,
    index: F,
    m_sign: F,
    sign: F,
    invalid: F,
) -> Vector[F]:
    value_out = empty_like(s)
    for i in items(s):
        h = h2[i]
        kk = k2[i]
        a = _lame_eigenvalue(h, kk, nu, e1, e2, qq, m, index)
        value = _lame_value(s[i], h, kk, nu, e1, e2, qq, m, a, sign, m_sign)
        outside = s[i] * 0.0 / (s[i] * 0.0)
        bad = (invalid > 0.5) or (h <= 0.0) or (h >= kk)
        value_out[i] = outside if bad else value
    return value_out


def ellip_harm(
    h2, k2, n: int, p: int, s, signm: int = 1, signn: int = 1, dtype: type = np.float64, device=None
) -> Tensor:
    """The Lamé function E^p_n(s) at each element of the broadcast of h2, k2 and s, as scipy.special.ellip_harm(h2, k2,
    n, p, s, signm, signn), returned flat. NaN outside the validated region (module docstring)."""
    with device or Device.current():
        h2_v, k2_v, s_v = _broadcast(h2, k2, s, dtype=dtype)
        n_max = 17 if dtype is np.float64 else 8
        scalars = _lame_scalars(n, p, (signm, signn), n_max, dtype)
        nu, e1, e2, qq, m, index, m_sign, sign, invalid = scalars
        return _harm_nodes(s_v, h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, sign, invalid)


@operation
def _legendre_pair[F: fp](x: F) -> tuple[F, F]:
    """P_32(x) and P_31(x) by the three-term recurrence."""
    p_prev = x * 0.0 + 1.0
    p_cur = x
    for k in range(2, 33):
        kf = x * 0.0 + k
        p_next = ((2.0 * kf - 1.0) * x * p_cur - (kf - 1.0) * p_prev) / kf
        p_prev = p_cur
        p_cur = p_next
    return p_cur, p_prev


@operation
def _gauss_legendre_node[F: fp](g: F) -> tuple[F, F]:
    """The g-th positive node x of the 32-point Gauss-Legendre rule (g = 0 is the largest) and its weight, by 8
    Newton steps on P_32 from the Tricomi guess, with w = 2 / ((1 - x^2) P_32'(x)^2) and
    P_32' = 32 (x P_32 - P_31) / (x^2 - 1)."""
    x = math.cos(math.pi * (g + 0.75) / 32.5)
    for _ in range(8):
        p_cur, p_prev = _legendre_pair(x)
        derivative = 32.0 * (x * p_cur - p_prev) / (x * x - 1.0)
        x = x - p_cur / derivative
    p_cur, p_prev = _legendre_pair(x)
    derivative = 32.0 * (x * p_cur - p_prev) / (x * x - 1.0)
    return x, 2.0 / ((1.0 - x * x) * derivative * derivative)


@operation
def _harm2_integrand[F: fp](theta: F, h2: F, k2: F, nu: F, e1: F, e2: F, qq: F, m: F, a: F, m_sign: F) -> F:
    """1 / (E(k / sin theta)^2 sqrt(1 - (h2 / k2) sin^2 theta)), the integrand of ellip_harm_2 in the variable theta."""
    sn = math.sin(theta)
    sigma = math.sqrt(k2) / sn
    value = _lame_value(sigma, h2, k2, nu, e1, e2, qq, m, a, theta * 0.0 + 1.0, m_sign)
    return 1.0 / (value * value * math.sqrt(1.0 - (h2 / k2) * sn * sn))


@kernel
def _harm2_nodes[F: fp](
    s: Vector[F],
    h2: Vector[F],
    k2: Vector[F],
    nu: F,
    e1: F,
    e2: F,
    qq: F,
    m: F,
    index: F,
    m_sign: F,
    two_n: F,
    invalid: F,
) -> Vector[F]:
    value_out = empty_like(s)
    for i in items(s):
        h = h2[i]
        kk = k2[i]
        x = s[i]
        a = _lame_eigenvalue(h, kk, nu, e1, e2, qq, m, index)
        at_s = _lame_value(x, h, kk, nu, e1, e2, qq, m, a, x * 0.0 + 1.0, m_sign)
        half = 0.5 * math.asin(math.sqrt(kk) / x)
        total = x * 0.0
        for g in range(16):
            node, weight = _gauss_legendre_node(x * 0.0 + g)
            upper = _harm2_integrand(half * (1.0 + node), h, kk, nu, e1, e2, qq, m, a, m_sign)
            lower = _harm2_integrand(half * (1.0 - node), h, kk, nu, e1, e2, qq, m, a, m_sign)
            total = total + weight * (upper + lower)
        integral = half * total / math.sqrt(kk)
        outside = x * 0.0 / (x * 0.0)
        bad = (invalid > 0.5) or (h <= 0.0) or (h >= kk) or (x * x <= kk)
        value_out[i] = outside if bad else two_n * at_s * integral
    return value_out


def ellip_harm_2(h2, k2, n: int, p: int, s, dtype: type = np.float64, device=None) -> Tensor:
    """The Lamé function of the second kind F^p_n(s) at each element of the broadcast of h2, k2 and s, as
    scipy.special.ellip_harm_2(h2, k2, n, p, s), returned flat. NaN outside the validated region (module docstring)."""
    with device or Device.current():
        h2_v, k2_v, s_v = _broadcast(h2, k2, s, dtype=dtype)
        n_max = 8 if dtype is np.float64 else 6
        nu, e1, e2, qq, m, index, m_sign, _, invalid = _lame_scalars(n, p, (1, 1), n_max, dtype)
        two_n = dtype(2 * n + 1)
        return _harm2_nodes(s_v, h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, two_n, invalid)


@kernel
def _normal_nodes[F: fp](
    h2: Vector[F], k2: Vector[F], nu: F, e1: F, e2: F, qq: F, m: F, index: F, m_sign: F, invalid: F
) -> Vector[F]:
    gamma_out = empty_like(h2)
    for i in items(h2):
        h = h2[i]
        kk = k2[i]
        a = _lame_eigenvalue(h, kk, nu, e1, e2, qq, m, index)
        one = h * 0.0 + 1.0
        diff = kk - h
        total = h * 0.0
        for j in range(32):
            theta = math.pi / 64.0 * (h * 0.0 + j + 0.5)
            x = math.sqrt(h) * math.sin(theta)
            x_value = _lame_value(x, h, kk, nu, e1, e2, qq, m, a, one, m_sign)
            inner = h * 0.0
            for k in range(32):
                phi = math.pi / 64.0 * (h * 0.0 + k + 0.5)
                sn = math.sin(phi)
                y = math.sqrt(h + diff * sn * sn)
                y_value = _lame_value(y, h, kk, nu, e1, e2, qq, m, a, one, m_sign)
                inner = inner + (y * y - x * x) * y_value * y_value / y
            total = total + x_value * x_value * inner / math.sqrt(kk - x * x)
        gamma = 8.0 * (math.pi / 64.0) * (math.pi / 64.0) * total
        outside = h * 0.0 / (h * 0.0)
        bad = (invalid > 0.5) or (h <= 0.0) or (kk < 1.5 * h) or (kk > 10.0 * h)
        gamma_out[i] = outside if bad else gamma
    return gamma_out


def ellip_normal(h2, k2, n: int, p: int, dtype: type = np.float64, device=None) -> Tensor:
    """The normalisation constant gamma^p_n at each element of the broadcast of h2 and k2, as
    scipy.special.ellip_normal(h2, k2, n, p), returned flat. NaN outside the validated region (module docstring)."""
    with device or Device.current():
        h2_v, k2_v = _broadcast(h2, k2, dtype=dtype)
        n_max = 8 if dtype is np.float64 else 5
        nu, e1, e2, qq, m, index, m_sign, _, invalid = _lame_scalars(n, p, (1, 1), n_max, dtype)
        return _normal_nodes(h2_v, k2_v, nu, e1, e2, qq, m, index, m_sign, invalid)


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
    return k * (1.0 - total) if m < 1.0 else math.where(m == 1.0, m * 0.0 + 1.0, math.nan)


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
def ellipeinc[F: fp](phi: F, m: F) -> F:
    """The incomplete elliptic integral of the second kind E(phi | m) = integral of sqrt(1 - m sin(t)**2) from 0 to phi,
    for 0 <= m <= 1. The period pi is reduced first, so any finite phi works; a NaN gives NaN."""
    periods = math.floor(phi / 3.141592653589793 + 0.5)
    reduced = phi - periods * 3.141592653589793
    return _second_reduced(reduced, m) + 2.0 * periods * ellipe(m)


@operation
def ellipj[F: fp](u: F, m: F) -> tuple[F, F, F, F]:
    """The Jacobi elliptic functions (sn, cn, dn, ph) of u with parameter m, for 0 <= m <= 1: ph is the amplitude, sn is
    sin(ph), cn is cos(ph), and dn is sqrt(1 - m sn**2)."""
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
    sine = math.tanh(u) if at_one else math.sin(phi0)
    cosine = 1.0 / math.cosh(u) if at_one else math.cos(phi0)
    delta = 1.0 / math.cosh(u) if at_one else math.sqrt(1.0 - m * sine * sine)
    amplitude = math.atan(math.sinh(u)) if at_one else phi0
    return sine, cosine, delta, amplitude


@Unary
@operation
def ellipk[F: fp](m: F) -> F:
    """The complete elliptic integral of the first kind K(m), the integral of dt / sqrt(1 - m sin(t)**2) over [0, pi/2],
    for
    m < 1 by pi / (2 agm(1, sqrt(1 - m))); infinity at m = 1, and NaN above it."""
    return (
        1.5707963267948966 / agm(1.0 + m * 0.0, math.sqrt(1.0 - m))
        if m < 1.0
        else math.where(m == 1.0, m * math.inf, math.nan)
    )


@operation
def _incomplete_reduced[F: fp](phi: F, m: F) -> F:
    """F(phi | m) for |phi| <= pi / 2: sin(phi) RF(cos**2 phi, 1 - m sin**2 phi, 1)."""
    s = math.sin(phi)
    c = math.cos(phi)
    return s * _carlson_rf(c * c, 1.0 - m * s * s, 1.0 + m * 0.0)


@Binary
@operation
def ellipkinc[F: fp](phi: F, m: F) -> F:
    """The incomplete elliptic integral of the first kind F(phi | m) = integral of dt / sqrt(1 - m sin(t)**2) from 0 to
    phi, for m <= 1; any larger m gives NaN."""
    periods = math.floor(phi / 3.141592653589793 + 0.5)
    reduced = phi - periods * 3.141592653589793
    value = _incomplete_reduced(reduced, m) + (phi * 0.0 if periods == 0.0 else 2.0 * periods * ellipk(m))
    return math.where(m <= 1.0, value, math.nan)


@operation
def ellipkm1[F: fp](p: F) -> F:
    """The complete elliptic integral K(m) at m = 1 - p, that is pi / (2 agm(1, sqrt p)), for p >= 0, which keeps its
    accuracy as p approaches zero; any other argument gives NaN. Infinity at p = 0."""
    return (
        1.5707963267948966 / agm(1.0 + p * 0.0, math.sqrt(p))
        if p > 0.0
        else math.where(p == 0.0, p * 0.0 + math.inf, math.nan)
    )


@operation
def elliprc[F: fp](x: F, y: F) -> F:
    """Carlson's degenerate integral RC(x, y) = RF(x, y, y), for x >= 0 and y > 0; any other argument gives NaN."""
    return math.where((x >= 0.0) and (y > 0.0), _carlson_rc(x, y), math.nan)


@operation
def elliprd[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RD(x, y, z), for x, y, z >= 0; a negative argument gives NaN, and the integral diverges to infinity at
    z = 0 and at x = y = 0."""
    diverges = (z == 0.0) or ((x == 0.0) and (y == 0.0))
    value = x * 0.0 + math.inf if diverges else _carlson_rd(x, y, z)
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), value, math.nan)


@operation
def elliprf[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RF(x, y, z), for x, y, z >= 0; a negative argument gives NaN, and the integral diverges to infinity
    when two of them are zero."""
    two_zero = ((x == 0.0) and (y == 0.0)) or ((x == 0.0) and (z == 0.0)) or ((y == 0.0) and (z == 0.0))
    value = x * 0.0 + math.inf if two_zero else _carlson_rf(x, y, z)
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), value, math.nan)


@operation
def elliprg[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RG(x, y, z) = (z RF(x, y, z) - (x - z)(y - z) RD(x, y, z) / 3 + sqrt(x y / z)) / 2, for x, y, z >= 0; a
    negative argument gives NaN."""
    p = z if z > 0.0 else x if x > 0.0 else y
    a = x if z > 0.0 else z
    b = y if (z > 0.0) or (x > 0.0) else z
    value = 0.5 * (p * _carlson_rf(a, b, p) - (a - p) * (b - p) * _carlson_rd(a, b, p) / 3.0 + math.sqrt(a * b / p))
    rg = 0.5 * math.sqrt(p) if (a == 0.0) and (b == 0.0) else value
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), rg, math.nan)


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
def elliprj[F: fp](x: F, y: F, z: F, p: F) -> F:
    """Carlson's RJ(x, y, z, p), for x, y, z >= 0 and p > 0; a negative argument or p = 0 gives NaN, and the integral
    diverges to infinity when two of x, y, z are zero."""
    two_zero = ((x == 0.0) and (y == 0.0)) or ((x == 0.0) and (z == 0.0)) or ((y == 0.0) and (z == 0.0))
    value = x * 0.0 + math.inf if two_zero else _carlson_rj(x, y, z, p)
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0) and (p > 0.0), value, math.nan)


@Unary
@operation
def entr[F: fp](x: F) -> F:
    """-x * log(x) for x above zero, zero at zero (either sign), -infinity below zero, and NaN for NaN (scipy entr)."""
    return -x * math.log(x) if x > 0.0 else math.where(x == 0.0, 0.0, math.where(x < 0.0, -math.inf, math.nan))


@operation
def erfcinv[F: fp](y: F) -> F:
    """The inverse complementary error function: the x with erfc(x) = y, for 0 <= y <= 2; y = 0 gives infinity, y = 2
    gives minus infinity, and any other argument gives NaN."""
    central = _giles(-math.log(y * (2.0 - y)), 1.0 - y)
    outer = math.abs(central)
    complement = y if y < 1.0 else 2.0 - y
    for _ in range(4):
        central = _erf_step(central, 1.0 - y)
        outer = _erfc_step(outer, complement)
    value = central if math.abs(y - 1.0) <= 0.5 else outer if y < 1.0 else -outer
    return (
        value
        if (y > 0.0) and (y < 2.0)
        else y * 0.0 + math.inf
        if y == 0.0
        else math.where(y == 2.0, y * 0.0 - math.inf, math.nan)
    )


@operation
def _erfcx_fraction[F: fp](x: F) -> F:
    """The Laplace continued fraction of erfcx for x >= 2, evaluated backwards over 80 fixed terms, divided by
    sqrt(pi); at x = inf the fraction is inf over inf, so the caller maps it to zero."""
    tail = x
    index = x * 0.0 + 80.0
    for _ in range(80):
        tail = x + index * 0.5 / tail
        index = index - 1.0
    return 0.5641895835477563 / tail


@operation
def erfcx[F: fp](x: F) -> F:
    """The scaled complementary error function exp(x**2) erfc(x): the continued fraction for x >= 2, and exp(x**2) times
    erfc(x) below, so a large negative x overflows to infinity. A NaN gives NaN."""
    large = math.where(x == math.inf, 0.0, _erfcx_fraction(x))
    return large if x >= 2.0 else math.exp(x * x) * math.erfc(x)


@operation
def erfi[F: fp](x: F) -> F:
    """The imaginary error function erfi(x) = -i erf(i x) = 2 exp(x**2) dawsn(x) / sqrt(pi): odd, zero at zero, and
    infinite once exp(x**2) overflows, which is for |x| above about 9.4 in float32 and about 26.6 in float64."""
    return 1.1283791670955126 * math.exp(x * x) * dawsn(x)


def erfi_wide[F: fp](x: F) -> F:
    """erfi for float64, the float64 row of erfi: exp(x**2) is corrected for the rounding of x * x by the exact residual
    of Dekker's split of x at 2**27 + 1."""
    square = x * x
    t = 134217729.0 * x
    high = t - (t - x)
    low = x - high
    residual = ((high * high - square) + 2.0 * high * low) + low * low
    return 1.1283791670955126 * math.exp(square) * (1.0 + residual) * dawsn(x)


@kernel
def _e1_series[F: fp](x: F) -> F:
    """E1(x) = -gamma - log(x) - sum of (-x)**k / (k * k!) over k, for 0 < x at most 1/2, where no term exceeds the
    result in size, so the sum does not cancel."""
    power = x * 0.0 + 1.0
    total = x * 0.0
    for k in range(1, 25):
        power = power * -x / k
        total = total + power / k
    return -0.5772156649015329 - math.log(x) - total


@kernel
def _e1_fraction[F: fp](x: F) -> F:
    """exp(-x) over the continued fraction of e**x E1(x), evaluated backward from depth 80: t_k = (x + 2k + 1) minus
    (k + 1)**2 over t_(k+1), for x above 1/2, where the fraction converges fast enough for float32."""
    t = x + 401.0
    for j in range(200):
        k = 199 - j
        t = (x + (2 * k + 1)) - (k + 1) * (k + 1) / t
    return math.exp(-x) / t


@Unary
@operation
def exp1[F: fp](x: F) -> F:
    """The exponential integral E1, the integral of e**-t / t from x to infinity: NaN below zero, infinity at zero, zero
    at infinity (scipy exp1)."""
    return _e1_fraction(x) if x > 0.5 else _e1_series(x) if x > 0.0 else math.where(x == 0.0, math.inf, math.nan)


@kernel
def _ei_series[F: fp](x: F) -> F:
    """Ei(x) = gamma + log(x) + sum of x**k / (k * k!) over k, for 0 < x at most 40: every term is positive, so the sum
    is accurate, and 110 terms reach far below float32 precision at 40."""
    power = x * 0.0 + 1.0
    total = x * 0.0
    for k in range(1, 111):
        power = power * x / k
        total = total + power / k
    return 0.5772156649015329 + math.log(x) + total


@kernel
def _ei_asymptotic[F: fp](x: F) -> F:
    """e**x / x times the tail sum, for x above 40; beyond 88 the exponential is taken in two factors, so the result
    overflows only where it does."""
    return (
        math.exp(x - 88.0) * (1.6516362549940e38 * _ei_tail_sum(x) / x)
        if x > 88.0
        else math.exp(x) * _ei_tail_sum(x) / x
    )


@Unary
@operation
def expi[F: fp](x: F) -> F:
    """The exponential integral Ei, the principal value of the integral of e**t / t; -E1(-x) below zero, -infinity at
    zero, and the sign of zero kept as scipy keeps it (scipy expi)."""
    return (
        -exp1(-x)
        if x < 0.0
        else math.where(
            x == 0.0,
            -math.inf,
            math.where(x == math.inf, math.inf, _ei_series(x) if x <= 40.0 else _ei_asymptotic(x)),
        )
    )


@Unary
@operation
def expit[F: fp](x: F) -> F:
    """The logistic function 1 / (1 + exp(-x)), the inverse of logit; it is 0 and 1 in the far tails. Measured on
    apple_m4 in float32 against scipy float64: max relative error 1.6e-7 (the test bound is 5e-7)."""
    positive = 1.0 / (1.0 + math.exp(-x))
    negative = math.exp(x) / (1.0 + math.exp(x))
    return negative if x < 0.0 else positive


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
    result = value if n == 1.0 else value * 0.0
    for k in range(1, 64):
        value = (decay - x * value) / k
        result = value if n == k + 1 else result
    return result


@Binary
@operation
def expn[F: fp](n: F, x: F) -> F:
    """The generalized exponential integral E_n(x) for an integer order n from 0 to 64, given as a float with an integer
    value: e**-x / x for n = 0, E1 for n = 1, 1 / (n - 1) at x = 0 for n at least 2, and NaN for a negative x, a
    non-integer n, or an order above 64 (scipy expn)."""
    invalid = (x < 0.0) or (n < 0.0) or (n > 64.0) or (n != math.floor(n))
    tail = _expn_fraction(x, n) if x > 1.0 else _expn_recurrence(x, n)
    positive = math.exp(-x) / x if n == 0.0 else tail
    at_zero = math.where(n < 2.0, math.inf, 1.0 / (n - 1.0))
    return math.where(invalid, math.nan, at_zero if x == 0.0 else positive)


@operation
def factorial2[F: fp](n: F) -> F:
    """The double factorial n!! of an integer n: the product of n, n - 2, ... down to 1 or 2, with 0!! and (-1)!! equal
    to 1 and a negative n giving zero, as scipy gives it."""
    value = n * 0.0 + 1.0
    term = n * 1.0
    for _ in range(171):
        value = value * term if term >= 1.0 else value
        term = term - 2.0
    value = n * 0.0 if n < 0.0 else value
    return math.where(_is_integer(n) > 0.0, value, math.nan)


@operation
def factorialk[F: fp](n: F, k: F) -> F:
    """The multi-factorial n(n - k)(n - 2k)... down to a positive factor, for an integer n and an integer k of at least
    1, as scipy.special.factorialk: a negative n gives zero, n = 0 gives 1, and a non-integer n or k is NaN."""
    value = n * 0.0 + 1.0
    term = n * 1.0
    for _ in range(171):
        value = value * term if term >= 1.0 else value
        term = term - k
    value = n * 0.0 if n < 0.0 else value
    valid = (_is_integer(n) > 0.0) and (_is_integer(k) > 0.0) and (k >= 1.0)
    return math.where(valid, value, math.nan)


@Binary
@operation
def fdim[F: fp](x: F, y: F) -> F:
    """The positive difference: x - y where x is above y, and +0 where it is not; a NaN operand gives NaN."""
    return x - y if x > y else math.where(x <= y, 0.0, x + y)


@operation
def fdtr[F: fp](dfn: F, dfd: F, x: F) -> F:
    """The F cumulative distribution with dfn and dfd degrees of freedom at x, the incomplete beta of w = dfn x / (dfn x
    + dfd), and NaN for a negative x or a non-positive dfn or dfd (scipy fdtr)."""
    w = 1.0 / (1.0 + dfd / (dfn * x))
    u = dfd / (dfd + dfn * x)
    value = math.betainc(dfn * 0.5, dfd * 0.5, w) if w <= 0.5 else math.betaincc(dfd * 0.5, dfn * 0.5, u)
    return math.where((x < 0.0) or (dfn <= 0.0) or (dfd <= 0.0), math.nan, value)


@operation
def fdtrc[F: fp](dfn: F, dfd: F, x: F) -> F:
    """The F survival function with dfn and dfd degrees of freedom at x, and NaN for a negative x or a non-positive dfn
    or dfd (scipy fdtrc). Its branch on w mirrors fdtr: the complement of the beta at w, or the beta at the directly
    computed u."""
    w = 1.0 / (1.0 + dfd / (dfn * x))
    u = dfd / (dfd + dfn * x)
    value = math.betaincc(dfn * 0.5, dfd * 0.5, w) if w <= 0.5 else math.betainc(dfd * 0.5, dfn * 0.5, u)
    return math.where((x < 0.0) or (dfn <= 0.0) or (dfd <= 0.0), math.nan, value)


@Quotient
@operation
def float_power[F: fp](x: F, y: F) -> F:
    """x to the power y in the operands' float type. NumPy's float_power computes in float64 for every input; krn keeps
    the operand type, so an f64 result on a target without f64 is refused by name rather than emulated."""
    return math.pow(x, y)


@Binary
@operation
def fmax[F: fp](x: F, y: F) -> F:
    """The larger of x and y, where a NaN operand gives way to the other one (IEEE maxNum, as NVIDIA's fmaxf): NaN only
    when both are NaN. Signed zeros compare as NumPy's fmax does, so fmax(-0.0, 0.0) is -0.0."""
    return y if x != x else x if y != y else x if x >= y else y


@Binary
@operation
def fmin[F: fp](x: F, y: F) -> F:
    """The smaller of x and y, where a NaN operand gives way to the other one (IEEE minNum, as NVIDIA's fminf): NaN only
    when both are NaN. Signed zeros compare as NumPy's fmin does, so fmin(-0.0, 0.0) is -0.0."""
    return y if x != x else x if y != y else x if x <= y else y


@operation
def fns(mask: u32, base: u32, offset: i32) -> u32:
    """The position of the n-th set bit of `mask` counted from bit `base`, as CUDA's __fns: upward for a positive
    `offset` and downward for a negative one, with the bit at `base` counted first. A zero `offset` gives `base` when
    its bit is set."""
    start = (base & 31).to(i32)
    step = math.where(offset < 0, -1, 1)
    wanted = (-offset if offset < 0 else offset) - 1
    found = u32(0xFFFFFFFF)
    position = start
    count = wanted
    for _ in range(32):
        inside = position >= 0 and position < 32
        probe = math.where(inside, position, 0).to(u32)
        hit = inside and ((mask >> probe) & 1) == 1 and found == 0xFFFFFFFF
        found = probe if hit and count == 0 else found
        count = count - 1 if hit else count
        position = position + step
    at_base = start.to(u32) if ((mask >> start.to(u32)) & 1) == 1 else u32(0xFFFFFFFF)
    return at_base if offset == 0 else found


@kernel
def _half_pi_square[F: fp](t: F) -> F:
    """The phase pi t**2 / 2 modulo 2 pi: t**2 is split into its float product and its exact fma error, and the
    product is reduced modulo 4 exactly, so the phase carries no rounding of t**2 however large t is."""
    hi = t * t
    return (math.pi * 0.5) * (hi - 4.0 * math.floor(hi * 0.25) + math.fma(t, t, -hi))


@kernel
def _fresnel_series[F: fp](x: F) -> tuple[F, F]:
    """S(x) and C(x) for 0 at most x at most 1.6 by their Maclaurin series in a = pi x**2 / 2 (Abramowitz and Stegun
    7.3.1 and 7.3.2): C = x sum (-1)**k a**(2k) / ((2k)! (4k + 1)) and S = (pi / 2) x**3 sum (-1)**k a**(2k) / ((2k +
    1)!"""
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
    """S(x) and C(x) for 1.6 below x at most 5 by composite 12-point Gauss-Legendre over 32 panels of [0, x]: on each
    panel the integrand is cos or sin of pi t**2 / 2, smooth over a length of at most 5/32, where the 12-point rule is
    exact to float64 rounding."""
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
    minus infinity, and NaN at NaN (scipy fresnel)."""
    ax = math.abs(x)
    s0, c0 = _fresnel_series(ax)
    s1, c1 = _fresnel_quadrature(ax)
    s2, c2 = _fresnel_asymptotic(ax)
    s = s0 if ax <= 1.6 else s1 if ax <= 5.0 else s2
    c = c0 if ax <= 1.6 else c1 if ax <= 5.0 else c2
    s = math.where(ax == math.inf, 0.5, s)
    c = math.where(ax == math.inf, 0.5, c)
    s = -s if x < 0.0 else s
    c = -c if x < 0.0 else c
    return math.where(x != x, math.nan, s), math.where(x != x, math.nan, c)


@Scaled
@operation
def frexp[F: fp](x: F) -> tuple[F, i32]:
    """The mantissa and exponent of x, as (m, e) with x = m * 2**e and 0.5 <= |m| < 1. Zero, infinity and NaN return
    themselves with exponent 0."""
    magnitude = math.abs(x)
    unit = math.copysign(1.0, magnitude)
    tiny = magnitude < 7.888609052210118e-31
    a = magnitude * 1.2676506002282294e30 if tiny else magnitude
    good = a > 0.0 and a < math.inf
    held = a if good else unit
    estimate = math.floor(math.log2(held)) + unit
    probe = math.ldexp(held, -estimate.to(i32))
    correction = unit if probe >= 1.0 else -unit if probe < 0.5 else unit - unit
    exponent = estimate + correction if good else unit - unit
    m = math.ldexp(held, -exponent.to(i32))
    bias = unit * 100.0 if tiny else unit - unit
    return math.copysign(m, x) if good else x, (exponent - bias if good else unit - unit).to(i32)


@Binary
@operation
def gammainccinv[F: fp](a: F, y: F) -> F:
    """The x with Q(a, x) = y, the inverse of gammaincc in x, for a > 0 and 0 <= y <= 1: infinity at y = 0 and zero at y
    = 1. At a = 0 those two ends are kept, as scipy's, and any other argument gives NaN."""
    solved = _gamma_invert(a, y, a * 0.0)
    value = a * 0.0 + math.inf if y == 0.0 else a * 0.0 if y == 1.0 else solved
    ends = (y == 0.0) or (y == 1.0)
    return math.where((a >= 0.0) and (y >= 0.0) and (y <= 1.0) and ((a > 0.0) or ends), value, math.nan)


@Binary
@operation
def gammaincinv[F: fp](a: F, y: F) -> F:
    """The x with P(a, x) = y, the inverse of gammainc in x, for a > 0 and 0 <= y <= 1: zero at y = 0 and infinity at y
    = 1. At a = 0 those two ends are kept, as scipy's, and any other argument gives NaN."""
    solved = _gamma_invert(a, y, a * 0.0 + 1.0)
    value = a * 0.0 if y == 0.0 else a * 0.0 + math.inf if y == 1.0 else solved
    ends = (y == 0.0) or (y == 1.0)
    return math.where((a >= 0.0) and (y >= 0.0) and (y <= 1.0) and ((a > 0.0) or ends), value, math.nan)


@Unary
@operation
def gammasgn[F: fp](x: F) -> F:
    """The sign of gamma(x): +1 for x > 0, and for a negative non-integer x the sign that alternates with each unit of
    floor(x)."""
    whole = math.floor(x)
    odd = math.floor(x * 0.5) * 2.0 != whole
    one = math.where(x != x, x, 1.0)
    sign = -one if odd else one
    value = one if x > 0.0 else sign
    pole = math.where(x == 0.0, math.copysign(1.0, x), math.nan)
    return pole if (x <= 0.0) and (x == whole) else value


@Binary
@operation
def gcd[I: ℤ](a: I, b: I) -> I:
    """Greatest common divisor of |a| and |b| by Euclid's algorithm, of each element of a tile; gcd(0, 0) is 0. The
    96 passes are more than any 64-bit pair needs. A finished pair divides no more, which also keeps the loop
    within what Intel's compiler finishes (docs/upstream/intel-igc-remainder-loop)."""
    x = math.abs(a) + 0 * b
    y = math.abs(b) + 0 * a
    for _ in range(96):
        if y != 0:
            rest = x % math.where(y == 0, 1, y)
            x = y
            y = rest
    return math.abs(x)


@operation
def gdtr[F: fp](a: F, b: F, x: F) -> F:
    """The gamma cumulative distribution with rate a and shape b at x: the incomplete gamma of shape b at a x, and NaN
    for a negative x (scipy gdtr)."""
    return math.where(x < 0.0, math.nan, math.gammainc(b, a * x))


@operation
def gdtrc[F: fp](a: F, b: F, x: F) -> F:
    """The gamma survival function with rate a and shape b at x, and NaN for a negative x (scipy gdtrc)."""
    return math.where(x < 0.0, math.nan, math.gammaincc(b, a * x))


@operation
def _gegenbauer[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """C_n^(alpha)(x), the Gegenbauer polynomial: C_0 = 1, C_1 = 2 alpha x,
    (k+1) C_(k+1) = 2 (k + alpha) x C_k - (k + 2 alpha - 1) C_(k-1)."""
    zero = _zero_like(x)
    one = zero + 1.0
    previous = one
    current = 2.0 * alpha * x
    index = one
    for _ in range(n - 1):
        following = (2.0 * (index + alpha) * x * current - (index + 2.0 * alpha - 1.0) * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    return zero if n < 0 else one if n == 0 else current


@operation
def gegenbauer[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The Gegenbauer polynomial C_n^(alpha)(x); scipy's eval_gegenbauer(n, alpha, x)."""
    return _gegenbauer(n, alpha, x)


@operation
def hadd(x: i32, y: i32) -> i32:
    """The average of x and y rounded down, without overflow: (x & y) + ((x ^ y) >> 1), as CUDA's __hadd."""
    return (x & y) + ((x ^ y) >> 1)


@Binary
@operation
def heaviside[F: fp](x: F, h0: F) -> F:
    """The step function: 0 below zero, 1 above it, and h0 at zero; a NaN x gives NaN."""
    return math.where(x < 0.0, 0.0, math.where(x > 0.0, 1.0, h0 if x == 0.0 else x))


@operation
def hermite[F: fp](n: i32 | int, x: F) -> F:
    """The physicists' Hermite polynomial H_n(x); scipy's eval_hermite(n, x)."""
    return _hermite(n, x, 2.0)


@operation
def hermite_polynomial_h[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.hermite_polynomial_h: the physicists' H_n(x), with torch's argument order."""
    return _hermite(n, x, 2.0)


@operation
def hermite_polynomial_he[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.hermite_polynomial_he: the probabilists' He_n(x), with torch's argument order."""
    return _hermite(n, x, 1.0)


@operation
def hermitenorm[F: fp](n: i32 | int, x: F) -> F:
    """The probabilists' Hermite polynomial He_n(x); scipy's eval_hermitenorm(n, x)."""
    return _hermite(n, x, 1.0)


@Binary
@operation
def huber[F: fp](delta: F, r: F) -> F:
    """Huber's loss: r * r / 2 for |r| at most delta, delta * (|r| - delta / 2) beyond; infinity for a negative delta
    (scipy huber)."""
    return math.where(
        delta < 0.0,
        math.inf,
        0.5 * r * r if math.abs(r) <= delta else delta * (math.abs(r) - 0.5 * delta),
    )


@operation
def _series_0f1[F: fp](b: F, z: F) -> F:
    """The sum over n of z**n / ((b)_n n!), by 300 fixed terms: the confluent series 0F1(; b; z). Each term is built
    from ratios that stay in range, so a sum too large for the type is infinity, not NaN."""
    term = z * 0.0 + 1.0
    total = term
    index = z * 0.0
    for _ in range(300):
        term = term * z / (b + index) / (index + 1.0)
        total = total + term
        index = index + 1.0
    return total


@operation
def hyp0f1[F: fp](b: F, z: F) -> F:
    """The confluent hypergeometric limit function 0F1(; b; z) = sum over n of z**n / ((b)_n n!), for b that is not a
    non-positive integer, and infinity where the sum overflows the type."""
    return _series_0f1(b, z)


@operation
def _series_2f1[F: fp](a: F, b: F, c: F, z: F) -> F:
    """The sum over n of (a)_n (b)_n z**n / ((c)_n n!), by 600 fixed terms: the Gauss series, for |z| below one."""
    term = z * 0.0 + 1.0
    total = term
    index = z * 0.0
    for _ in range(600):
        term = term * (a + index) * (b + index) * z / ((c + index) * (index + 1.0))
        total = total + term
        index = index + 1.0
    return total


@operation
def _series_2f1_long[F: fp](a: F, b: F, c: F, z: F) -> F:
    """The sum over n of (a)_n (b)_n z**n / ((c)_n n!), by 3000 fixed terms: the Gauss series for z up to 0.99, whose
    terms fall only like 0.99**n."""
    term = z * 0.0 + 1.0
    total = term
    index = z * 0.0
    for _ in range(3000):
        term = term * (a + index) * (b + index) * z / ((c + index) * (index + 1.0))
        total = total + term
        index = index + 1.0
    return total


@operation
def hyp2f1[F: fp](a: F, b: F, c: F, z: F) -> F:
    """The Gauss hypergeometric function 2F1(a, b; c; z), for z below one and c that is not a non-positive integer; at z
    of zero it is one for every c, as in SciPy.

    Near z of one and a whole c - a - b, where the connection formula divides by zero, it sums the series itself or
    Euler's form of it, whichever has terms that fall."""
    direct = _series_2f1(a, b, c, z * 0.0 if z < -0.5 else z)
    pfaff_z = z / (z - 1.0) if z < -0.5 else z * 0.0
    pfaff = math.exp(-a * math.log(1.0 - z)) * _series_2f1(a, c - b, c, pfaff_z)
    value = pfaff if z < -0.5 else direct
    gap = c - a - b
    w = 1.0 - z
    power = math.exp(gap * math.log(w))
    first = (math.gamma(c) / math.gamma(c - a)) * (math.gamma(gap) / math.gamma(c - b))
    second = power * (math.gamma(c) / math.gamma(a)) * (math.gamma(-gap) / math.gamma(b))
    connected = first * _series_2f1(a, b, 1.0 - gap, w) + second * _series_2f1(c - a, c - b, gap + 1.0, w)
    falls = gap > 0.0
    summed = _series_2f1_long(a if falls else c - a, b if falls else c - b, c, z) * (1.0 if falls else power)
    near_one = summed if math.abs(gap - math.round(gap)) < 0.1 else connected
    return math.where(z == 0.0, 1.0, value if z <= 0.9 else math.where(z < 1.0, near_one, math.nan))


@operation
def hyperu[F: fp](a: F, b: F, z: F) -> F:
    """Tricomi's confluent hypergeometric function U(a, b, z), for a > 0 and z > 0, by its integral (DLMF 13.4.4): U =
    exp(-gammaln(a)) integral over t > 0 of exp(-z t) t**(a - 1) (1 + t)**(b - a - 1)."""
    c = b - a - 1.0
    top = math.log((a + math.abs(c) + 1.0) / z) + 10.0
    low_bound = top * 0.0 - 60.0
    high_bound = top
    for _ in range(64):
        middle = (low_bound + high_bound) * 0.5
        slope = a + c * math.expit(middle) - z * math.exp(middle)
        low_bound = middle if slope > 0.0 else low_bound
        high_bound = high_bound if slope > 0.0 else middle
    peak = (low_bound + high_bound) * 0.5
    peak_exponent = a * peak - z * math.exp(peak) + c * math.softplus(peak)
    step = a * 0.0 + 0.028125
    total = a * 0.0
    index = a * 0.0
    for _ in range(641):
        theta = (index - 320.0) * step
        u = peak + math.sinh(theta)
        total = total + math.exp(a * u - z * math.exp(u) + c * math.softplus(u) - peak_exponent) * math.cosh(theta)
        index = index + 1.0
    value = math.exp(peak_exponent - math.gammaln(a)) * step * total
    positive = value if a > 0.0 else math.where(a == 0.0, 1.0, math.nan)
    at_zero = math.where(
        a > 0.0,
        math.where(b < 1.0, math.gamma(1.0 - b) / math.gamma(a - b + 1.0), math.inf),
        1.0,
    )
    return positive if z > 0.0 else math.where((z == 0.0) and (a >= 0.0), at_zero, math.nan)


@operation
def ilogb[F: fp](x: F) -> i32:
    """The unbiased exponent of x as an integer: floor(log2 |x|) for a finite nonzero x. Zero gives INT_MIN, and
    infinity and NaN give INT_MAX, the glibc values, since C leaves them to the implementation."""
    _, exponent = math.frexp(x)
    low = exponent * 0 - 2147483647 - 1
    high = exponent * 0 + 2147483647
    return low if x == 0.0 else exponent - 1 if math.isfinite(x) else high


@Modulus
@operation
def imag[F: fp](x: F) -> F:
    """The imaginary part of x, a float of the type of the parts: a real operand has a zero one."""
    return x.dtype(0.0)


@Binary
@operation
def inv_boxcox[F: fp](y: F, lmbda: F) -> F:
    """The inverse Box-Cox transform, (lmbda * y + 1)**(1 / lmbda), and exp(y) at a zero lmbda; NaN where the base is
    negative (scipy inv_boxcox)."""
    return math.exp(y) if lmbda == 0.0 else math.exp(_log1p_over(lmbda, y))


@Binary
@operation
def inv_boxcox1p[F: fp](y: F, lmbda: F) -> F:
    """The inverse Box-Cox transform shifted by one, (1 + lmbda * y)**(1 / lmbda) - 1, and expm1(y) at a zero lmbda; NaN
    where the base is negative (scipy inv_boxcox1p)."""
    return math.expm1(y) if lmbda == 0.0 else math.expm1(_log1p_over(lmbda, y))


@Predicate
@operation
def isinf[F: fp](x: F) -> u1:
    """True for an infinite x, of either sign; a NaN is not infinite."""
    return u1(x - x != 0.0 and x == x)


@operation
def jacobi[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """The Jacobi polynomial P_n^(alpha, beta)(x); scipy's eval_jacobi(n, alpha, beta, x)."""
    return _jacobi(n, alpha, beta, x)


@kernel
def _j_series_order[F: fp](x: F, order: F) -> F:
    """J(order) of x for 0 at most x at most 4 and an integer order: (x / 2)**order / order! times the series in
    -(x / 2)**2
    with the term ratio -(x**2 / 4) / (j (j + order)), 30 terms."""
    one = x * 0.0 + 1.0
    half = x * 0.5
    lead = one
    for k in range(1, 256):
        lead = lead * half / k if order >= k else lead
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
    f(k+1), normalized by J0 + 2 sum of J(2j) = 1."""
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
        value = below if order == k - 1 else value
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
    value = f0 if order == 0.0 else value
    return value / total


@Binary
@operation
def jn[F: fp](n: F, x: F) -> F:
    """The Bessel function of the first kind of an integer order n, from -255 to 255: J(-n) = (-1)**n J(n), J(-x) =
    (-1)**n J(x), zero at zero for n nonzero, NaN at infinity, and NaN for a non-integer order (scipy jn gives the real
    order there, which krn does not compute)."""
    order = math.abs(n)
    ax = math.abs(x)
    large_j, _ = _jy_large_nonneg(order, ax)
    value = (
        _j_series_order(ax, order)
        if ax <= 4.0
        else _miller_j_order(ax, order)
        if ax <= 300.0
        else math.where(order <= 255.5, large_j, math.nan)
    )
    j0_value = j0(ax)
    j1_value = j1(ax)
    value = j0_value if order == 0.0 else j1_value if order == 1.0 else value
    odd = order - 2.0 * math.floor(order * 0.5) == 1.0
    value = (-value if odd else value) if n < 0.0 else value
    value = (-value if odd else value) if x < 0.0 else value
    return math.where((order > 255.0) or (order != math.floor(order)), math.nan, value)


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
    infinity (scipy k1)."""
    quarter = x * x * 0.25
    a = ((_k1_small_ratio(quarter) + 8.69547128677368164e-02) * quarter * quarter + quarter * 0.5 + 1.0) * x * 0.5
    small = _k1_series_ratio(x * x) * x + 1.0 / x + math.log(x) * a
    ratio = _k1_large_ratio(1.0 / x) + 1.45034217834472656
    large = (
        ratio * math.exp(-x) / math.sqrt(x)
        if x < 700.0
        else ratio * math.exp(-x * 0.5) / math.sqrt(x) * math.exp(-x * 0.5)
    )
    value = small if x <= 1.0 else large
    return math.where(x < 0.0, math.nan, math.where(x == 0.0, math.inf, value))


@kernel
def _divergence_series[F: fp](t: F) -> F:
    """Sum of (-t)**j / ((j + 2) * (j + 1)) for j below 100, so that (1 + t) * log1p(t) - t is t**2 times it: at
    |t| = 3/4 the last term is 6e-17 of the first."""
    power = t * 0.0 + 1.0
    total = t * 0.0
    for j in range(100):
        total = total + power / ((j + 2) * (j + 1))
        power = power * -t
    return total


@Binary
@operation
def kl_div[F: fp](x: F, y: F) -> F:
    """x * log(x / y) - x + y for positive x and y, computed as y * t**2 * S(t) with t = (x - y) / y while |t| is below
    3/4, so the difference of nearby terms does not cancel; y for x zero and y not below zero; infinity when x or y is
    below zero, or x is positive and y is zero; NaN when either is NaN (scipy kl_div)."""
    t = (x - y) / y
    near = y * t * t * _divergence_series(t)
    ratio = x / y
    far = x * (math.log(ratio) if ratio > 1e-30 and ratio < 1e30 else math.log(x) - math.log(y)) - x + y
    return math.where(
        math.isnan(x) or math.isnan(y),
        math.nan,
        math.where(
            x < 0.0 or y < 0.0,
            math.inf,
            y if x == 0.0 else math.where(y == 0.0, math.inf, near if math.abs(x - y) < 0.75 * y else far),
        ),
    )


@operation
def laguerre[F: fp](n: i32 | int, x: F) -> F:
    """The Laguerre polynomial L_n(x); scipy's eval_laguerre(n, x)."""
    return _laguerre(n, x)


@operation
def laguerre_polynomial_l[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.laguerre_polynomial_l: L_n(x), with torch's argument order."""
    return _laguerre(n, x)


@operation
def _lambertw_principal[F: fp](x: F) -> F:
    """W0(x) for x >= -1/e: a branch-point series near -1/e, log1p up to 3, and log x - log log x above, then Halley."""
    root = math.sqrt(2.0 * (2.718281828459045 * x + 1.0))
    near = -1.0 + root - root * root / 3.0
    far = math.log1p(x)
    large = math.log(x) - math.log(math.log(x))
    w = near if x < -0.3 else far if x < 3.0 else large
    for _ in range(8):
        e = math.exp(w)
        f = w * e - x
        w = w - (x * 0.0 if f == 0.0 else f / (e * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0)))
    return x if x == math.inf else w


@operation
def lambertw[F: fp](x: F) -> F:
    """The principal real branch of the Lambert W function, scipy.special.lambertw(x, 0) for real x >= -1/e; any x below
    -1/e gives NaN, where scipy returns the real part of the complex value."""
    branch_point = -0.36787944117144233
    return x * 0.0 + math.nan if x < branch_point else _lambertw_principal(x)


@operation
def _lambertw_minus_one[F: fp](x: F) -> F:
    """W_-1(x) for -1/e <= x < 0: the branch-point series with the minus root near -1/e, and log(-x) - log(-log(-x))
    above -0.3, then Halley. Zero gives minus infinity."""
    root = math.sqrt(2.0 * (2.718281828459045 * x + 1.0))
    near = -1.0 - root - root * root / 3.0
    far = math.log(-x) - math.log(-math.log(-x))
    w = near if x < -0.3 else far
    for _ in range(8):
        e = math.exp(w)
        f = w * e - x
        w = w - (x * 0.0 if f == 0.0 else f / (e * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0)))
    return x * 0.0 - math.inf if x == 0.0 else w


@operation
def lambertw_minus_one[F: fp](x: F) -> F:
    """The branch k = -1 of the real Lambert W function, scipy.special.lambertw(x, -1) for -1/e <= x < 0; zero gives
    minus infinity, and any other x gives NaN, since the branch is real only there."""
    branch_point = -0.36787944117144233
    inside = (x >= branch_point) and (x <= 0.0)
    return _lambertw_minus_one(x) if inside else x * 0.0 + math.nan


@Binary
@operation
def lcm[I: ℤ](a: I, b: I) -> I:
    """Least common multiple of |a| and |b|, zero when either is zero, as NumPy gives it. A scalar form, as gcd."""
    divisor = gcd(a, b)
    return math.abs(a // math.where(divisor == 0, 1, divisor) * b)


@operation
def legendre_polynomial_p[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.legendre_polynomial_p: P_n(x), with torch's argument order."""
    return _legendre(n, x)


@operation
def llrint[F: fp](x: F) -> i64:
    """x rounded to the nearest integer, ties to even, as an i64: C's llrint. The value is exact while |x| is below
    2**63; beyond that range C leaves the result unspecified."""
    whole = math.trunc(x)
    frac = x - whole
    sign = x * 0.0 - 1.0 if x < 0.0 else x * 0.0 + 1.0
    odd = whole - 2.0 * math.floor(whole * 0.5) != 0.0
    step = sign if math.abs(frac) > 0.5 else x * 0.0 if math.abs(frac) < 0.5 else sign if odd else x * 0.0
    return (whole + step).to(i64)


@operation
def llround[F: fp](x: F) -> i64:
    """x rounded to the nearest integer, ties away from zero, as an i64: C's llround. The value is exact while |x| is
    below 2**63; beyond that range C leaves the result unspecified."""
    whole = math.trunc(x)
    frac = x - whole
    sign = x * 0.0 - 1.0 if x < 0.0 else x * 0.0 + 1.0
    return (whole + (sign if math.abs(frac) >= 0.5 else x * 0.0)).to(i64)


@Unary
@operation
def log_expit[F: fp](x: F) -> F:
    """log(expit(x)) = -softplus(-x), finite for every finite x, so the far lower tail keeps its digits."""
    return -math.softplus(-x)


@operation
def _log_ndtr[F: fp](x: F, splitter: float, error: float) -> F:
    """log_ndtr with the splitter and the constant's rounding of the type (see `_erfc_corrected`). erfcx is insensitive
    to the rounding of its argument, so only the upper branch's erfc needs the correction."""
    lower = math.log(0.5 * math.erfcx(-x * 0.7071067811865476)) - 0.5 * x * x
    upper = math.log1p(-0.5 * _erfc_corrected(x, splitter, error))
    return lower if x < 0.0 else upper


@Unary
@operation
def log_ndtr[F: fp](x: F) -> F:
    """The natural log of ndtr, finite far into the lower tail: below zero it is log(erfcx(-x / sqrt 2) / 2) - x**2 / 2,
    and above zero log1p(-erfc(x / sqrt 2) / 2)."""
    return _log_ndtr(x, 4097.0, 1.2101617104478969e-08)


@Normalized
@operation
def log_softmax[E: fp](x: Tile[E], axis=-1) -> Tile[E]:
    """x less its largest lane, less the log of the sum of the exponentials of that, along `axis`.

    The largest lane goes first, which is exact, so a line far from zero keeps its digits where `x - logsumexp(x)`
    rounds the line's offset into one float32 (0.004 at 100,000). A line that `softmax` gives no weights is NaN."""
    moved = x - x.max(axis=axis, keepdims=True)
    return moved - math.log(exp(moved).sum(axis=axis, keepdims=True), method="precise")


@Binary
@operation
def logaddexp[F: fp](x: F, y: F) -> F:
    """log(e**x + e**y) without overflow: the larger operand plus log1p of e to the minus gap. Two infinities of one
    sign give that infinity, and a NaN operand gives NaN."""
    gap = x - y
    return x + math.log1p(math.exp(-gap)) if gap > 0.0 else y + math.log1p(math.exp(gap)) if gap <= 0.0 else x + y


@Binary
@operation
def logaddexp2[F: fp](x: F, y: F) -> F:
    """log2(2**x + 2**y) without overflow, the base-two form of logaddexp: the larger operand plus log1p of two to the
    minus gap, over ln 2."""
    gap = x - y
    return (
        x + math.log1p(math.exp2(-gap)) * 1.4426950408889634
        if gap > 0.0
        else y + math.log1p(math.exp2(gap)) * 1.4426950408889634
        if gap <= 0.0
        else x + y
    )


@operation
def logb[F: fp](x: F) -> F:
    """The unbiased exponent of x as a float: floor(log2 |x|). Zero gives minus infinity, infinity gives infinity and
    NaN gives NaN, as C's logb does."""
    _, exponent = math.frexp(x)
    return x * 0.0 - math.inf if x == 0.0 else (exponent - 1).to(x.dtype) if math.isfinite(x) else x * x


@operation
def _lpmv_value[F: fp](m: i32 | int, order: F, v: F, x: F) -> F:
    """P_v^m(x) by the series above, with 200 terms. The integer m is static and drives the prefactor loop; order is
    the same m as a float, for the arithmetic of the series."""
    z = (1.0 - x) * 0.5
    prefactor = x * 0.0 + 1.0
    root = math.sqrt(1.0 - x * x)
    count = x * 0.0
    for _ in range(m):
        prefactor = prefactor * (0.5 * (count - v) * (count + v + 1.0) / (count + 1.0)) * root
        count = count + 1.0
    term = x * 0.0 + 1.0
    total = term
    for k in range(200):
        step = x * 0.0 + k
        term = term * (order - v + step) * (order + v + 1.0 + step) / ((order + 1.0 + step) * (step + 1.0)) * z
        total = total + term
    return prefactor * total


@kernel
def _lpmv_nodes[F: fp](index: Vector[F], m: i32 | int, order: F, v: F, x_min: F, v_max: F) -> Vector[F]:
    value_out = empty_like(index)
    for i in items(index):
        x = index[i]
        value = _lpmv_value(m, order, v, x)
        outside = x * 0.0 / (x * 0.0)
        value_out[i] = outside if x < x_min else outside if v > v_max else value
    return value_out


@kernel
def _lpmv_whole[F: fp](index: Vector[F], m: int, n: int) -> Vector[F]:
    """P_n^m for a whole degree `n`, by the recurrence in the degree from P_m^m."""
    value_out = empty_like(index)
    for i in items(index):
        x = index[i]
        root = math.sqrt(1.0 - x * x)
        below, here = x * 0.0, x * 0.0 + 1.0
        for j in range(m):
            here = here * -(2 * j + 1) * root
        for k in range(m, n):
            below, here = here, ((2 * k + 1) * x * here - (k + m) * below) / (k - m + 1)
        value_out[i] = here if n >= m else x * 0.0
    return value_out


def lpmv(m: int, v: float, x, dtype: type = np.float64, device=None) -> Tensor:
    """The associated Legendre function P_v^m(x) for integer m >= 0, with the Condon-Shortley phase of scipy's `lpmv`.

    A whole degree is right for every x of [-1, 1]. For a fractional one the series holds from x = -0.7 up to degree
    12.5 in float64, and from 0.9 up to 10 in float32: elsewhere the result is NaN."""
    with device or Device.current():
        if m < 0:
            raise ValueError(f"lpmv needs an order m >= 0, got m = {m}")
        values = np.asarray(x, dtype=dtype)
        if v >= 0 and float(v).is_integer():
            return _lpmv_whole(values, m, int(v))
        order, degree = dtype(m), dtype(v)
        x_min, v_max = (-0.7, 12.5) if dtype is np.float64 else (0.9, 10.0)
        return _lpmv_nodes(values, m, order, degree, dtype(x_min), dtype(v_max))


@operation
def _q_first_order[F: fp](k: F, q_k: F, q_km1: F, x: F) -> F:
    """Q_k^1(x) = k (x Q_k - Q_(k-1)) / sqrt(1 - x^2), with Q_0^1 = -1 / sqrt(1 - x^2) (Ferrers, scipy's sign)."""
    root = math.sqrt(1.0 - x * x)
    return -1.0 / root if k < 0.5 else k * (x * q_k - q_km1) / root


@operation
def _q_order_chain[F: fp](mu: F, k: F, q_k: F, q_k1: F, x: F, count: int) -> F:
    """Q_k^mu(x) from Q_k^0 = q_k and Q_k^1 = q_k1, by the recurrence in the order (Ferrers, DLMF 14.10.6):
    Q^(t+2) = -2 (t + 1) x / sqrt(1 - x^2) Q^(t+1) - (k - t) (k + t + 1) Q^t, run for count steps and frozen at mu."""
    root = math.sqrt(1.0 - x * x)
    below = q_k
    above = q_k1
    for t in range(count):
        step = x * 0.0 + t
        following = -2.0 * (step + 1.0) * x * above / root - (k - step) * (k + step + 1.0) * below
        advance = step < mu - 1.0
        below = above if advance else below
        above = following if advance else above
    return q_k if mu < 0.5 else above


@operation
def _q_order_and_derivative[F: fp](mu: F, k: F, x: F, count: int) -> tuple[F, F]:
    """Q_k^mu(x) and its derivative in x, from the degree pairs at k and k + 1 (the derivative identity needs k + 1)."""
    q_k1, q_k = _q_degree_pair(k + 1.0, x, count)
    _, q_km1 = _q_degree_pair(k, x, count)
    value = _q_order_chain(mu, k, q_k, _q_first_order(k, q_k, q_km1, x), x, count)
    above = _q_order_chain(mu, k + 1.0, q_k1, _q_first_order(k + 1.0, q_k1, q_k, x), x, count)
    derivative = ((mu - k - 1.0) * above + (k + 1.0) * x * value) / (1.0 - x * x)
    return value, derivative


@kernel
def _lqmn_nodes[F: fp](index: Vector[F], x: F, width: F) -> tuple[Vector[F], Vector[F]]:
    q_out = empty_like(index)
    qd_out = empty_like(index)
    for i in items(index):
        mu = math.floor(index[i] / width)
        k = index[i] - mu * width
        q, qd = _q_order_and_derivative(mu, k, x, index.shape[0])
        q_out[i] = q
        qd_out[i] = qd
    return q_out, qd_out


def lqmn(m: int, n: int, z: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The values and derivatives of Q_nu^mu for mu = 0 to m and nu = 0 to n at real z in (-1, 1), as scipy.special.lqmn
    (m, n, z), except the shape: krn returns row-major flat arrays of length (m + 1) (n + 1), so element (mu, nu) is at
    mu (n + 1) + nu."""
    if m < 0 or n < 0:
        raise ValueError(f"lqmn needs orders m >= 0 and n >= 0, got m = {m}, n = {n}")
    return launch_rule(_lqmn_nodes, (m + 1) * (n + 1), dtype, device, float(z), float(n + 1))


@kernel
def _lqn_nodes[F: fp](index: Vector[F], x: F) -> tuple[Vector[F], Vector[F]]:
    q_out = empty_like(index)
    qd_out = empty_like(index)
    for i in items(index):
        k = index[i]
        q, q_prev = _q_degree_pair(k, x, index.shape[0])
        qd = 1.0 / (1.0 - x * x) if k < 0.5 else k * (x * q - q_prev) / (x * x - 1.0)
        q_out[i] = q
        qd_out[i] = qd
    return q_out, qd_out


def lqn(n: int, z: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The values and derivatives of Q_0 to Q_n at real z in (-1, 1), as scipy.special.lqn(n, z): two arrays of length
    n + 1. Q_0 = atanh(z) and the recurrence in the degree; NaN outside (-1, 1)."""
    if n < 0:
        raise ValueError(f"lqn needs an order n >= 0, got n = {n}")
    return launch_rule(_lqn_nodes, n + 1, dtype, device, float(z))


def mathieu_a(m: int, q, dtype: type = np.float64, device=None) -> Tensor:
    """The characteristic value a_m(q) at each q of an array, as scipy.special.mathieu_a(m, q), for integer m >= 0: the
    cosine basis with base 0 (m even, n = m/2) or base 1 with the +q shift (m odd, n = (m - 1)/2). NaN for q > 80 or
    m > 21."""
    if m < 0:
        raise ValueError(f"mathieu_a needs an order m >= 0, got m = {m}")
    if m % 2 == 0:
        return _characteristic(q, 0.0, 1.0, 0.0, m // 2, dtype, device)
    return _characteristic(q, 1.0, 0.0, 1.0, (m - 1) // 2, dtype, device)


def mathieu_b(m: int, q, dtype: type = np.float64, device=None) -> Tensor:
    """The characteristic value b_m(q) at each q of an array, as scipy.special.mathieu_b(m, q), for integer m >= 1: the
    sine basis with base 2 (m even, n = m/2 - 1) or base 1 with the -q shift (m odd, n = (m - 1)/2). NaN for q > 80 or
    m > 21."""
    if m < 1:
        raise ValueError(f"mathieu_b needs an order m >= 1, got m = {m}")
    if m % 2 == 0:
        return _characteristic(q, 2.0, 0.0, 0.0, m // 2 - 1, dtype, device)
    return _characteristic(q, 1.0, 0.0, -1.0, (m - 1) // 2, dtype, device)


def mathieu_cem(m: int, q: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The even periodic Mathieu function cem(m, q, x) and its derivative in x (radians), at each x of an array given in
    degrees, as scipy.special.mathieu_cem(m, q, x). Normalised as scipy: the integral over [0, 2 pi] of its square is
    pi."""
    if m < 0:
        raise ValueError(f"mathieu_cem needs an order m >= 0, got m = {m}")
    x_radians = np.asarray(x, dtype=np.float64) * np.pi / 180.0
    if m % 2 == 0:
        return _periodic(x_radians, q, 0.0, 1.0, 0.0, m // 2, 0.0, m, dtype, device)
    return _periodic(x_radians, q, 1.0, 0.0, 1.0, (m - 1) // 2, 0.0, m, dtype, device)


def mathieu_sem(m: int, q: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The odd periodic Mathieu function sem(m, q, x) and its derivative in x (radians), at each x of an array given in
    degrees, as scipy.special.mathieu_sem(m, q, x). Normalised as scipy: the integral over [0, 2 pi] of its square is
    pi."""
    if m < 1:
        raise ValueError(f"mathieu_sem needs an order m >= 1, got m = {m}")
    x_radians = np.asarray(x, dtype=np.float64) * np.pi / 180.0
    if m % 2 == 0:
        return _periodic(x_radians, q, 2.0, 0.0, 0.0, m // 2 - 1, 1.0, m, dtype, device)
    return _periodic(x_radians, q, 1.0, 0.0, -1.0, (m - 1) // 2, 1.0, m, dtype, device)


@kernel
def mean_abs[E: fp](x: Tile[E], axis=-1, keepdims=False) -> Tile[E] | E:
    """The mean magnitude of a float tile over `axis`."""
    return abs(x).mean(axis=axis, keepdims=keepdims)


@Pair
@operation
def modf[F: fp](x: F) -> tuple[F, F]:
    """The fractional and whole parts of x, as (fraction, whole), both with x's sign. An infinite x has a zero fraction
    and a NaN gives NaN in both parts."""
    whole = math.trunc(x)
    fraction = x - whole if x - x == 0.0 else math.copysign(0.0, x)
    return x if x != x else fraction, x if x != x else whole


@operation
def mul24(x: i32, y: i32) -> i32:
    """The low 32 bits of the product of the signed low 24 bits of x and of y, as CUDA's __mul24."""
    return ((x << 8) >> 8) * ((y << 8) >> 8)


@operation
def mul64hi[S: i64](x: S, y: S) -> S:
    """The high 64 bits of the signed 128-bit product of x and y, as CUDA's __mul64hi: the unsigned high part, less y
    where x is negative and less x where y is negative."""
    unsigned_x = x.to(u64)
    unsigned_y = y.to(u64)
    high = umul64hi(unsigned_x, unsigned_y)
    high = high - (unsigned_y if x < 0 else unsigned_y * 0) - (unsigned_x if y < 0 else unsigned_x * 0)
    return high.to(x.dtype)


@native(Apple, air={(U32, U32): "air.mul_hi.u.i32"})
@native(NV, nvvm={(U32, U32): "__nv_umulhi"})
@operation
def umulhi(x: u32, y: u32) -> u32:
    """The upper word of an unsigned 32-by-32-bit product."""
    return ((x.to(u64) * y.to(u64)) >> 32).to(u32)


@operation
def mulhi(x: i32, y: i32) -> i32:
    """The high 32 bits of the signed product of x and y, as CUDA's __mulhi."""
    unsigned_x = x.to(u32)
    unsigned_y = y.to(u32)
    high = umulhi(unsigned_x, unsigned_y)
    high = high - (unsigned_y if x < 0 else unsigned_y * 0) - (unsigned_x if y < 0 else unsigned_x * 0)
    return high.to(i32)


@operation
def multigammaln[F: fp](a: F, d: int) -> F:
    """The multivariate log-gamma function of dimension d: the sum of gammaln(a - j / 2) for j < d, plus d(d - 1) / 4
    times log(pi), for a > (d - 1) / 2 and an integer d of at most 16; any other argument gives NaN."""
    zero = math.copysign(0.0, a)
    dimension = zero + d
    total = zero
    shift = zero
    index = zero
    for _ in range(16):
        total = total + (gammaln(a - shift) if index < dimension else zero)
        shift = shift + 0.5
        index = index + 1.0
    constant = dimension * (dimension - 1.0) * 0.25 * 1.1447298858494002
    return math.where(a > (dimension - 1.0) * 0.5, total + constant, math.nan)


@operation
def nbdtr[F: fp](k: F, n: F, p: F) -> F:
    """The negative binomial cumulative distribution: the probability of at most k failures before n successes of
    probability p, with k floored; NaN below k = 0 and for a non-positive n (scipy nbdtr)."""
    kf = math.floor(k)
    return math.where((kf < 0.0) or (n <= 0.0), math.nan, math.betainc(n, kf + 1.0, p))


@operation
def nbdtrc[F: fp](k: F, n: F, p: F) -> F:
    """The negative binomial survival function, with k floored; NaN below k = 0 and for a non-positive n (scipy
    nbdtrc)."""
    kf = math.floor(k)
    return math.where((kf < 0.0) or (n <= 0.0), math.nan, math.betainc(kf + 1.0, n, 1.0 - p))


@Unary
@operation
def ndtri[F: fp](p: F) -> F:
    """The inverse of ndtr: the x with Phi(x) = p, for 0 <= p <= 1; p = 0 gives minus infinity, p = 1 gives infinity,
    and any other argument gives NaN. It is -sqrt(2) erfcinv(2 p)."""
    return -1.4142135623730951 * math.erfcinv(2.0 * p)


@Unary
@operation
def ndtri_exp[F: fp](y: F) -> F:
    """The inverse of log_ndtr: ndtri(exp(y)) for y <= 0, and minus infinity at minus infinity."""
    x = -math.sqrt(-2.0 * y)
    for _ in range(4):
        x = x - (math.log_ndtr(x) - y) * 1.2533141373155001 * math.erfcx(-x * 0.7071067811865476)
    lower = x if (y < -8.0) and (y > -math.inf) else math.ndtri(math.exp(y))
    return lower if y < -0.6931471805599453 else -math.ndtri(-math.expm1(y))


@operation
def norm3d[F: fp](a: F, b: F, c: F) -> F:
    """The Euclidean length sqrt(a * a + b * b + c * c)."""
    x, y, z = math.abs(a), math.abs(b), math.abs(c)
    largest = math.fmax(math.fmax(x, y), z)
    endless = math.isinf(x) or math.isinf(y) or math.isinf(z)
    p, q, r = x / largest, y / largest, z / largest
    return math.where(endless, math.inf, _length(largest, p * p + q * q + r * r, x + y + z))


@operation
def norm4d[F: fp](a: F, b: F, c: F, d: F) -> F:
    """The Euclidean length of four values, scaled as `norm3d` scales three."""
    x, y, z, w = math.abs(a), math.abs(b), math.abs(c), math.abs(d)
    largest = math.fmax(math.fmax(x, y), math.fmax(z, w))
    endless = math.isinf(x) or math.isinf(y) or math.isinf(z) or math.isinf(w)
    p, q, r, s = x / largest, y / largest, z / largest, w / largest
    total = p * p + q * q + r * r + s * s
    return math.where(endless, math.inf, _length(largest, total, x + y + z + w))


def obl_ang1(m: int, n: int, c, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The oblate angular function and its derivative in x, as scipy.special.obl_ang1(m, n, c, x). NaN outside the
    validated region (module docstring)."""
    return _angular(m, n, c, x, -1.0, dtype, device)


def obl_ang1_cv(m: int, n: int, c, cv, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The oblate angular function with the characteristic value cv given, as scipy.special.obl_ang1_cv(m, n, c,
    cv, x)."""
    return _angular_given(m, n, c, cv, x, -1.0, dtype, device)


def obl_cv(m: int, n: int, c, dtype: type = np.float64, device=None) -> Tensor:
    """The oblate characteristic value cv(m, n, c) at each c of an array, as scipy.special.obl_cv(m, n, c), returned
    flat. NaN outside the validated region (module docstring)."""
    return _spheroidal_characteristic(m, n, c, -1.0, dtype, device)


@operation
def _owens_integrand[F: fp](h: F, t: F) -> F:
    """exp(-h**2 (1 + t**2) / 2) / (1 + t**2), the integrand of Owen's T at the point t."""
    return math.exp(-0.5 * h * h * (1.0 + t * t)) / (1.0 + t * t)


@operation
def _owens_pair[F: fp](h: F, a: F, node: float, weight: float) -> F:
    """The weighted integrand at the two points of [0, a] that a symmetric pair of Gauss-Legendre nodes +-node on
    [-1, 1] maps to."""
    return weight * (_owens_integrand(h, a * (0.5 - 0.5 * node)) + _owens_integrand(h, a * (0.5 + 0.5 * node)))


@operation
def _owens_quadrature[F: fp](h: F, a: F) -> F:
    """(1 / (2 pi)) integral of exp(-h**2 (1 + t**2) / 2) / (1 + t**2) over [0, a] for 0 <= a <= 1, by 24-point
    Gauss-Legendre quadrature: the integrand is analytic on the interval, and the rule reaches double precision."""
    total = (
        _owens_pair(h, a, 0.9951872199970213, 0.0123412297999872)
        + _owens_pair(h, a, 0.9747285559713095, 0.028531388628933663)
        + _owens_pair(h, a, 0.9382745520027328, 0.04427743881741981)
        + _owens_pair(h, a, 0.8864155270044011, 0.05929858491543678)
        + _owens_pair(h, a, 0.820001985973903, 0.0733464814110803)
        + _owens_pair(h, a, 0.7401241915785544, 0.08619016153195327)
        + _owens_pair(h, a, 0.6480936519369755, 0.09761865210411388)
        + _owens_pair(h, a, 0.5454214713888396, 0.10744427011596563)
        + _owens_pair(h, a, 0.4337935076260451, 0.1155056680537256)
        + _owens_pair(h, a, 0.3150426796961634, 0.12167047292780339)
        + _owens_pair(h, a, 0.1911188674736163, 0.1258374563468283)
        + _owens_pair(h, a, 0.06405689286260563, 0.12793819534675216)
    )
    return total * a * 0.5 * 0.15915494309189535


@operation
def owens_t[F: fp](h: F, a: F) -> F:
    """Owen's T function T(h, a) = (1 / (2 pi)) integral from 0 to a of exp(-h**2 (1 + t**2) / 2) / (1 + t**2), even in
    h and odd in a."""
    magnitude = math.abs(a)
    height = math.abs(h)
    inside = _owens_quadrature(height, magnitude * 0.0 + 1.0 if magnitude > 1.0 else magnitude)
    scaled = magnitude * height
    cdf_h, tail_h = math.ndtr(height), math.ndtr(-height)
    cdf_ah, tail_ah = math.ndtr(scaled), math.ndtr(-scaled)
    outside = (
        0.5 * cdf_h * tail_ah
        + 0.5 * cdf_ah * tail_h
        - _owens_quadrature(scaled, 1.0 / magnitude if magnitude > 1.0 else magnitude * 0.0)
    )
    value = outside if magnitude > 1.0 else inside
    sign = a * 0.0 - 1.0 if a < 0.0 else a * 0.0 + 1.0
    return sign * value


@operation
def partial_remainder[F: fp](ax: F, ay: F) -> tuple[F, i32]:
    """|x| modulo |y| for non-negative operands with |y| nonzero and finite: (m, q) with |x| = n |y| + m, 0 <= m < |y|,
    and q the quotient n modulo 8. A |x| below |y| gives m = |x| and q = 0."""
    _, ex = math.frexp(ax)
    _, ey = math.frexp(ay)
    span = ex - ey if ex > ey else ex * 0
    t = math.ldexp(ay, span)
    t = t * 0.5 if t > ax else t
    low = span * 0
    for _ in range(span + 2):
        subtract = (ax >= t) and (t >= ay)
        level = low * 0 + 4 if t == ay * 4.0 else low * 0 + 2 if t == ay * 2.0 else low * 0
        level = low * 0 + 1 if t == ay else level
        low = low + (level if subtract else low * 0)
        ax = ax - t if subtract else ax
        t = t * 0.5
    return ax, low & 7


@kernel
def _pbdv_nodes[F: fp](
    index: Vector[F],
    v: F,
    x_switch: F,
    x_max: F,
    v_min: F,
    v_max: F,
) -> tuple[Vector[F], Vector[F]]:
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index):
        x = index[i]
        value, slope = _pcf_point(v, x, x_switch)
        outside = x * 0.0 / (x * 0.0)
        invalid = (math.abs(x) > x_max) or (v < v_min) or (v > v_max)
        value_out[i] = outside if invalid else value
        slope_out[i] = outside if invalid else slope
    return value_out, slope_out


def pbdv(v: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """D_v(x) and D_v'(x) at each x of an array, as scipy.special.pbdv(v, x), for real v."""
    with device or Device.current():
        values = np.asarray(x, dtype=dtype)
        order = dtype(v)
        switch, x_max, v_min, v_max = _pcf_bounds(dtype)
        return _pbdv_nodes(values, order, switch, x_max, v_min, v_max)


@kernel
def _pbvv_nodes[F: fp](
    index: Vector[F],
    v: F,
    x_switch: F,
    x_max: F,
    v_min: F,
    v_max: F,
    sine_min: F,
) -> tuple[Vector[F], Vector[F]]:
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index):
        x = index[i]
        direct, direct_slope = _pcf_point(v, x, x_switch)
        mirror, mirror_slope = _pcf_point(v, -x, x_switch)
        sine = math.sin(3.141592653589793 * v)
        twice = 2.0 * v
        whole = math.floor(twice)
        half_odd = (twice == whole) and (whole - 2.0 * math.floor(whole * 0.5) == 1.0)
        cosine = v * 0.0 if half_odd else math.cos(3.141592653589793 * v)
        scale = 1.0 / (math.gamma(v + 1.0) * sine)
        value = scale * (cosine * direct - mirror)
        slope = scale * (cosine * direct_slope + mirror_slope)
        outside = x * 0.0 / (x * 0.0)
        invalid = (math.abs(x) > x_max) or (v < v_min) or (v > v_max) or (math.abs(sine) < sine_min)
        value_out[i] = outside if invalid else value
        slope_out[i] = outside if invalid else slope
    return value_out, slope_out


def pbvv(v: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """V_v(x) and V_v'(x) at each x of an array, as scipy.special.pbvv(v, x), for real v."""
    with device or Device.current():
        values = np.asarray(x, dtype=dtype)
        order = dtype(v)
        switch, x_max, v_min, v_max = _pcf_bounds(dtype)
        sine_min = dtype(0.05)
        return _pbvv_nodes(values, order, switch, x_max, v_min, v_max, sine_min)


@operation
def _log_gamma_modulus[F: fp](shift: F, y: F) -> F:
    """ln|Gamma(shift + i y)| for shift > 0: ln Gamma(shift) - (1/2) sum_k ln(1 + y^2/(shift + k)^2), with 400 terms
    and the tail sum_(k >= 400) ln(1 + y^2/(shift + k)^2) from its integral approximation to second order."""
    total = shift * 0.0
    for k in range(400):
        t = shift + (shift * 0.0 + k)
        total = total + math.log(1.0 + y * y / (t * t))
    t_tail = shift + 399.5
    tail = y * y / t_tail - y * y * y * y / (2.0 * t_tail * t_tail * t_tail)
    return math.gammaln(shift) - 0.5 * (total + tail)


@operation
def _initial_values[F: fp](a: F) -> tuple[F, F]:
    """W(a, 0) and W'(a, 0) from the moduli of the Gamma ratio, with y = a / 2."""
    y = 0.5 * a
    difference = _log_gamma_modulus(a * 0.0 + 0.25, y) - _log_gamma_modulus(a * 0.0 + 0.75, y)
    ratio = math.exp(0.5 * difference)
    w0 = 0.5946035575013605 * ratio
    wp0 = -0.8408964152537145 / ratio
    return w0, wp0


@operation
def _even_series[F: fp](a: F, x: F) -> tuple[F, F]:
    """The even real Maclaurin solution y_e(x) and its derivative."""
    x2 = x * x
    x4 = x2 * x2
    s_prev = x * 0.0
    s = x * 0.0 + 1.0
    value = s
    slope_sum = x * 0.0
    for m in range(60):
        mf = (x * 0.0 + m) * 2.0
        s_next = (a * x2 * s - 0.25 * x4 * s_prev) / ((mf + 2.0) * (mf + 1.0))
        value = value + s_next
        slope_sum = slope_sum + (mf + 2.0) * s_next
        s_prev = s
        s = s_next
    x_safe = x * 0.0 + 1.0 if x == 0.0 else x
    slope = x * 0.0 if x == 0.0 else slope_sum / x_safe
    return value, slope


@operation
def _odd_series[F: fp](a: F, x: F) -> tuple[F, F]:
    """The odd real Maclaurin solution y_o(x) and its derivative, from r_m = c_(2m+1) x^(2m), generated directly by
    r_(m+1) = (a x^2 r_m - x^4 r_(m-1) / 4) / ((2m+3)(2m+2)), with y_o = x sum r_m and y_o' = sum (2m+1) r_m."""
    x2 = x * x
    x4 = x2 * x2
    r_prev = x * 0.0
    r = x * 0.0 + 1.0
    value = r
    slope = r
    for m in range(60):
        mf = (x * 0.0 + m) * 2.0
        r_next = (a * x2 * r - 0.25 * x4 * r_prev) / ((mf + 3.0) * (mf + 2.0))
        value = value + r_next
        slope = slope + (mf + 3.0) * r_next
        r_prev = r
        r = r_next
    return x * value, slope


@operation
def _weber_at[F: fp](a: F, x: F) -> tuple[F, F]:
    """W(a, x) and W'(a, x) as the combination of the even and odd series with the initial values."""
    w0, wp0 = _initial_values(a)
    even, even_slope = _even_series(a, x)
    odd, odd_slope = _odd_series(a, x)
    return w0 * even + wp0 * odd, w0 * even_slope + wp0 * odd_slope


@kernel
def _pbwa_nodes[F: fp](index: Vector[F], a: F, x_max: F) -> tuple[Vector[F], Vector[F]]:
    value_out = empty_like(index)
    slope_out = empty_like(index)
    for i in items(index):
        x = index[i]
        value, slope = _weber_at(a, x)
        outside = x * 0.0 / (x * 0.0)
        invalid = math.abs(x) > x_max
        value_out[i] = outside if invalid else value
        slope_out[i] = outside if invalid else slope
    return value_out, slope_out


def pbwa(a: float, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """W(a, x) and W'(a, x) at each x of an array, as scipy.special.pbwa(a, x), for real a."""
    with device or Device.current():
        values = np.asarray(x, dtype=dtype)
        order = dtype(a)
        x_max = dtype(6.0) if -4.0 <= a <= 2.0 else dtype(-1.0)
        return _pbwa_nodes(values, order, x_max)


@operation
def pdtr[F: fp](k: F, m: F) -> F:
    """The Poisson cumulative distribution of mean m at k, with k floored; NaN below k = 0 (scipy pdtr)."""
    kf = math.floor(k)
    return math.where(kf < 0.0, math.nan, math.gammaincc(kf + 1.0, m))


@operation
def pdtrc[F: fp](k: F, m: F) -> F:
    """The Poisson survival function of mean m at k, with k floored; NaN below k = 0 (scipy pdtrc)."""
    kf = math.floor(k)
    return math.where(kf < 0.0, math.nan, math.gammainc(kf + 1.0, m))


@operation
def _perm_product[F: fp](n: F, k: F) -> F:
    """prod over j < k of (n - j), the permutation count N!/(N - k)! for an integer k of at most 170."""
    value = n * 0.0 + 1.0
    index = n * 0.0
    for _ in range(170):
        take = index < k
        value = value * (n - index) if take else value
        index = index + 1.0
    return value


@operation
def perm[F: fp](n: F, k: F) -> F:
    """The permutation count N!/(N - k)!, as scipy.special.perm: zero when n or k is negative or k exceeds n, and the
    generalized value for a real n or k."""
    integer = (k == math.floor(k)) and (k <= 170.0)
    product = _perm_product(n, k)
    ratio = math.gamma(n + 1.0) / math.gamma(n - k + 1.0)
    logarithmic = math.exp(math.gammaln(n + 1.0) - math.gammaln(n - k + 1.0))
    value = product if integer else ratio if n <= 34.0 else logarithmic
    return n * 0.0 if (n < 0.0) or (k < 0.0) or (k > n) else value


@operation
def _poch_log[F: fp](z: F, m: F) -> F:
    """log(gamma(z + m) / gamma(z)) for z > 0 and z + m > 0, as m log z + (z + m - 1/2) log1p(m / z) - m plus the
    Stirling remainders c(z + m) - c(z) (see _beta_stirling), so the large logarithms of gamma never meet."""
    near = math.abs(m) < 0.5 * z
    ratio = math.log1p(m / z) if near else math.log((z + m) / z)
    return m * math.log(z) + (z + m - 0.5) * ratio - m + _beta_stirling(z + m) - _beta_stirling(z)


@Binary
@operation
def poch[F: fp](z: F, m: F) -> F:
    """The Pochhammer symbol gamma(z + m) / gamma(z) for z > 0 and z + m > 0, and as scipy's for z = 0 (1 at m = 0, 0
    above); any other argument gives NaN."""
    product = z * 0.0 + 1.0
    for k in range(16):
        product = product * (z + k) if m > k else product
    value = product if (m >= 0.0) and (m == math.floor(m)) and (m <= 16.0) else math.exp(_poch_log(z, m))
    value = (z * 0.0 + 1.0 if m == 0.0 else z * 0.0) if z == 0.0 else value
    return math.where(((z > 0.0) and (z + m > 0.0)) or ((z == 0.0) and (m >= 0.0)), value, math.nan)


@Binary
@operation
def powm1[F: fp](x: F, y: F) -> F:
    """x**y - 1, accurate when x is near one: expm1 of y * log(x), for x >= 0; any other x gives NaN. At x = 0 it is -1
    for a positive y, 0 for y = 0 and infinity for a negative y, as scipy's."""
    value = x * 0.0 if y == 0.0 else math.expm1(y * math.log(x))
    return math.where(x >= 0.0, value, math.nan)


def pro_ang1(m: int, n: int, c, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The prolate angular function S(m, n, c, x) and its derivative in x at each element of the broadcast of c and x,
    as scipy.special.pro_ang1(m, n, c, x), returned flat. NaN outside the validated region (module docstring)."""
    return _angular(m, n, c, x, 1.0, dtype, device)


def pro_ang1_cv(m: int, n: int, c, cv, x, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The prolate angular function with the characteristic value cv given, as scipy.special.pro_ang1_cv(m, n, c,
    cv, x)."""
    return _angular_given(m, n, c, cv, x, 1.0, dtype, device)


def pro_cv(m: int, n: int, c, dtype: type = np.float64, device=None) -> Tensor:
    """The prolate characteristic value cv(m, n, c) at each c of an array, as scipy.special.pro_cv(m, n, c), returned
    flat. NaN outside the validated region (module docstring)."""
    return _spheroidal_characteristic(m, n, c, 1.0, dtype, device)


@Binary
@operation
def pseudo_huber[F: fp](delta: F, r: F) -> F:
    """The pseudo-Huber loss, delta**2 * (sqrt(1 + (r / delta)**2) - 1), computed without overflow or cancellation: as
    |r| squared over 1 + sqrt(1 + (r / delta)**2) inside |r| < delta, and as delta * |r| over sqrt(1 + (delta / r)**2) +
    delta / |r| beyond."""
    t = math.abs(r) / delta
    s = delta / math.abs(r)
    near = math.abs(r) * (math.abs(r) / (1.0 + math.sqrt(1.0 + t * t)))
    far = math.abs(r) * (delta / (math.sqrt(1.0 + s * s) + s))
    finite = near if math.abs(r) < delta else far
    return math.where(
        delta < 0.0,
        math.inf,
        math.where(delta == 0.0 or r == 0.0, 0.0, math.where(math.isfinite(delta), finite, math.nan)),
    )


@kernel
def ptp[E: fp](x: Tile[E], axis=-1, keepdims=False) -> Tile[E] | E:
    """NumPy's `ptp`, peak to peak: the largest lane of a tile over `axis` less its smallest."""
    return x.max(axis=axis, keepdims=keepdims) - x.min(axis=axis, keepdims=keepdims)


@operation
def radian[F: fp](d: F, m: F, s: F) -> F:
    """The angle of d degrees, m minutes and s seconds in radians: (d + m / 60 + s / 3600) pi / 180. The test bound is
    relative 1e-6 with an absolute floor of 1e-6, over d in [-180, 180] and m, s in [0, 60)."""
    return (d + m / 60.0 + s / 3600.0) * 0.017453292519943295


@Unary
@operation
def rcbrt[F: fp](x: F) -> F:
    """The reciprocal of the cube root of x, with the sign of x: a zero gives an infinity and an infinity a zero."""
    return 1.0 / math.cbrt(x)


@Binary
@operation
def rel_entr[F: fp](x: F, y: F) -> F:
    """x * log(x / y) for positive x and y, through log1p((x - y) / y) within half of y, and through log(x / y) beyond;
    zero for x zero and y not below zero; infinity when x or y is below zero, or x is positive and y is zero; NaN when
    either is NaN (scipy rel_entr)."""
    near = x * math.log1p((x - y) / y)
    ratio = x / y
    far = x * (math.log(ratio) if ratio > 1e-30 and ratio < 1e30 else math.log(x) - math.log(y))
    return math.where(
        math.isnan(x) or math.isnan(y),
        math.nan,
        math.where(
            x < 0.0 or y < 0.0,
            math.inf,
            math.where(x == 0.0, 0.0, math.where(y == 0.0, math.inf, near if math.abs(x - y) < 0.5 * y else far)),
        ),
    )


@operation
def remquo[F: fp](x: F, y: F) -> tuple[F, i32]:
    """The IEEE remainder of x by y, with the quotient's sign (that of x / y) and its last three bits, as C's remquo.
    The quotient is 0 where the remainder is NaN. Exact."""
    m, low = partial_remainder(math.abs(x), math.abs(y))
    half = math.abs(y) - m
    up = m > half
    odd_tie = (m == half) and ((low & 1) == 1)
    round_up = up or odd_tie
    value = math.copysign(half if round_up else m, -x if round_up else x)
    count = (low + (low * 0 + 1 if round_up else low * 0)) & 7
    negative = math.copysign(1.0, x) * math.copysign(1.0, y) < 0.0
    quotient = low * 0 - count if negative else count
    invalid = (y == 0.0) or math.isinf(x) or math.isnan(x) or math.isnan(y)
    return math.where(invalid, math.nan, value), low * 0 if invalid else quotient


@Binary
@operation
def rhypot[F: fp](x: F, y: F) -> F:
    """The reciprocal of sqrt(x * x + y * y), formed without overflow or underflow of the squares."""
    return 1.0 / math.hypot(x, y)


@operation
def rnorm3d[F: fp](a: F, b: F, c: F) -> F:
    """The reciprocal of `norm3d(a, b, c)`."""
    return 1.0 / norm3d(a, b, c)


@operation
def rnorm4d[F: fp](a: F, b: F, c: F, d: F) -> F:
    """The reciprocal of `norm4d(a, b, c, d)`."""
    return 1.0 / norm4d(a, b, c, d)


@kernel
def _chebyc_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x_out[i] = -2.0 * math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))
        w_out[i] = 2.0 * 3.141592653589793 / nf
    return x_out, w_out


def roots_chebyc(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Chebyshev rule for weight 1 / sqrt(4 - x**2) on [-2, 2], as scipy.special.roots_chebyc(n): nodes
    -2 cos((2k + 1) pi / (2n)) and weights 2 pi / n."""
    return launch_rule(_chebyc_nodes, n, dtype, device)


@kernel
def _chebys_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        theta = 3.141592653589793 * (index[i] + 1.0) / (nf + 1.0)
        x_out[i] = -2.0 * math.cos(theta)
        s = math.sin(theta)
        w_out[i] = 2.0 * 3.141592653589793 / (nf + 1.0) * s * s
    return x_out, w_out


def roots_chebys(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Chebyshev rule of the second kind for weight sqrt(4 - x**2) on [-2, 2], as scipy.special.roots_chebys(n):
    nodes -2 cos((k + 1) pi / (n + 1)) and weights 2 pi / (n + 1) sin**2."""
    return launch_rule(_chebys_nodes, n, dtype, device)


@kernel
def _chebyt_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x_out[i] = -math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))
        w_out[i] = 3.141592653589793 / nf
    return x_out, w_out


def roots_chebyt(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Gauss-Chebyshev rule of the first kind for weight 1 / sqrt(1 - x**2), as scipy.special.roots_chebyt(n): the
    closed-form nodes -cos((2k + 1) pi / (2n)) and the constant weights pi / n."""
    return launch_rule(_chebyt_nodes, n, dtype, device)


@kernel
def _chebyu_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        theta = 3.141592653589793 * (index[i] + 1.0) / (nf + 1.0)
        x_out[i] = -math.cos(theta)
        s = math.sin(theta)
        w_out[i] = 3.141592653589793 / (nf + 1.0) * s * s
    return x_out, w_out


def roots_chebyu(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Gauss-Chebyshev rule of the second kind for weight sqrt(1 - x**2), as scipy.special.roots_chebyu(n): nodes
    -cos((k + 1) pi / (n + 1)) and weights pi / (n + 1) sin**2."""
    return launch_rule(_chebyu_nodes, n, dtype, device)


def roots_gegenbauer(n: int, alpha: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Gegenbauer nodes and weights for weight (1 - x**2)**(alpha - 1/2) on [-1, 1], as
    scipy.special.roots_gegenbauer(n, alpha): the Jacobi rule with alpha = beta = alpha - 1/2. Requires alpha > -1/2."""
    if not alpha > -0.5:
        raise ValueError(f"the Gegenbauer rule needs alpha > -1/2, got alpha = {alpha}")
    return launch_rule(_jacobi_nodes, n, dtype, device, alpha - 0.5, alpha - 0.5)


def roots_genlaguerre(n: int, alpha: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Laguerre nodes and weights for weight x**alpha e**(-x) on [0, inf), as
    scipy.special.roots_genlaguerre(n, alpha): ascending nodes, weights summing to Gamma(alpha + 1). Requires
    alpha > -1."""
    if not alpha > -1.0:
        raise ValueError(f"the generalized Laguerre rule needs alpha > -1, got alpha = {alpha}")
    return launch_rule(_genlaguerre_nodes, n, dtype, device, alpha)


@kernel
def _hermite_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x = _hermite_root(n, nf, index[i])
        x_out[i] = x
        w_out[i] = _hermite_christoffel(n, x)
    return x_out, w_out


def roots_hermite(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Hermite nodes and weights for weight e**(-x**2), as scipy.special.roots_hermite(n): ascending
    nodes, weights summing to sqrt(pi)."""
    return launch_rule(_hermite_nodes, n, dtype, device)


@kernel
def _hermitenorm_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x = _hermite_root(n, nf, index[i])
        x_out[i] = 1.4142135623730951 * x
        w_out[i] = 1.4142135623730951 * _hermite_christoffel(n, x)
    return x_out, w_out


def roots_hermitenorm(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Hermite nodes and weights for the probabilists' weight e**(-x**2 / 2), as
    scipy.special.roots_hermitenorm(n): the nodes sqrt(2) times those of roots_hermite, and weights sqrt(2) times
    theirs, which sum to sqrt(2 pi)."""
    return launch_rule(_hermitenorm_nodes, n, dtype, device)


def roots_jacobi(n: int, alpha: float, beta: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Jacobi nodes and weights for weight (1 - x)**alpha (1 + x)**beta on [-1, 1], as
    scipy.special.roots_jacobi(n, alpha, beta): ascending nodes. Requires alpha > -1 and beta > -1."""
    if not (alpha > -1.0 and beta > -1.0):
        raise ValueError(f"the Jacobi rule needs alpha > -1 and beta > -1, got alpha = {alpha}, beta = {beta}")
    return launch_rule(_jacobi_nodes, n, dtype, device, alpha, beta)


def roots_laguerre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Laguerre nodes and weights for weight e**(-x) on [0, inf), as scipy.special.roots_laguerre(n):
    ascending nodes, weights summing to 1. Newton on the orthonormal Laguerre function from the Hilb start; Christoffel
    weights."""
    return launch_rule(_genlaguerre_nodes, n, dtype, device, 0.0)


@kernel
def _legendre_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x = _legendre_root(n, nf, index[i])
        x_out[i] = x
        w_out[i] = _legendre_weight(n, nf, x)
    return x_out, w_out


def roots_legendre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Legendre nodes and weights, as scipy.special.roots_legendre(n): ascending nodes, weights
    summing to 2."""
    return launch_rule(_legendre_nodes, n, dtype, device)


@kernel
def _sh_chebyt_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x_out[i] = (1.0 - math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))) * 0.5
        w_out[i] = 3.141592653589793 / nf
    return x_out, w_out


def roots_sh_chebyt(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Chebyshev rule of the first kind on [0, 1] for weight 1 / sqrt(x (1 - x)), as
    scipy.special.roots_sh_chebyt(n): nodes (1 - cos((2k + 1) pi / (2n))) / 2 and weights pi / n."""
    return launch_rule(_sh_chebyt_nodes, n, dtype, device)


@kernel
def _sh_chebyu_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        theta = 3.141592653589793 * (index[i] + 1.0) / (nf + 1.0)
        x_out[i] = (1.0 - math.cos(theta)) * 0.5
        s = math.sin(theta)
        w_out[i] = 3.141592653589793 / (nf + 1.0) * s * s * 0.25
    return x_out, w_out


def roots_sh_chebyu(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Chebyshev rule of the second kind on [0, 1] for weight sqrt(x (1 - x)), as
    scipy.special.roots_sh_chebyu(n): nodes (1 - cos((k + 1) pi / (n + 1))) / 2 and weights pi / (4 (n + 1)) sin**2."""
    return launch_rule(_sh_chebyu_nodes, n, dtype, device)


@kernel
def _sh_jacobi_nodes[F: fp](index: Vector[F], alpha: F, beta: F) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    scale = math.exp(-(alpha + beta + 1.0) * 0.6931471805599453)
    for i in items(index):
        x = _jacobi_root(n, alpha, beta, nf, index[i])
        x_out[i] = (1.0 + x) * 0.5
        w_out[i] = _jacobi_weight(n, alpha, beta, nf, x) * scale
    return x_out, w_out


def roots_sh_jacobi(n: int, p: float, q: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point shifted Gauss-Jacobi nodes and weights on [0, 1] for weight x**(q - 1) (1 - x)**(p - q), as
    scipy.special.roots_sh_jacobi(n, p, q): nodes (1 + t) / 2 of the Jacobi rule with alpha = p - q (the exponent of 1 -
    t) and beta = q - 1 (the exponent of 1 + t), and weights scaled by 2**(-p)."""
    if not (q > 0.0 and p - q > -1.0):
        raise ValueError(f"the shifted Jacobi rule needs q > 0 and p - q > -1, got p = {p}, q = {q}")
    return launch_rule(_sh_jacobi_nodes, n, dtype, device, p - q, q - 1.0)


@kernel
def _sh_legendre_nodes[F: fp](index: Vector[F]) -> tuple[Vector[F], Vector[F]]:
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index):
        x = _legendre_root(n, nf, index[i])
        x_out[i] = (1.0 + x) * 0.5
        w_out[i] = _legendre_weight(n, nf, x) * 0.5
    return x_out, w_out


def roots_sh_legendre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Gauss-Legendre rule on [0, 1], as scipy.special.roots_sh_legendre(n): nodes (1 + x) / 2 of
    roots_legendre, and weights that sum to 1."""
    return launch_rule(_sh_legendre_nodes, n, dtype, device)


@operation
def sad(x: i32, y: i32, z: u32) -> u32:
    """|x - y| + z modulo 2**32, the sum of an absolute difference of two signed integers and an unsigned one, as
    CUDA's __sad. The difference is formed in u32, which holds the distance of any 2 values of i32."""
    return (x.to(u32) - y.to(u32) if x > y else y.to(u32) - x.to(u32)) + z


@operation
def sh_chebyt[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Chebyshev polynomial of the first kind T_n(2x - 1); scipy's eval_sh_chebyt(n, x)."""
    return _chebyshev(n, 2.0 * x - 1.0, 1)


@operation
def sh_chebyu[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Chebyshev polynomial of the second kind U_n(2x - 1); scipy's eval_sh_chebyu(n, x)."""
    return _chebyshev(n, 2.0 * x - 1.0, 2)


@operation
def sh_jacobi[F: fp](n: i32 | int, p: F, q: F, x: F) -> F:
    """The shifted Jacobi polynomial G_n(p, q, x) = P_n^(p - q, q - 1)(2x - 1) / binom(2n + p - 1, n), scipy's
    normalization, for p > 0; scipy's eval_sh_jacobi(n, p, q, x). The factor is exp of gammaln differences."""
    degree = _zero_like(x)
    for _ in range(n):
        degree = degree + 1.0
    scale = math.exp(gammaln(degree + 1.0) + gammaln(degree + p) - gammaln(2.0 * degree + p))
    return scale * _jacobi(n, p - q, q - 1.0, 2.0 * x - 1.0)


@operation
def sh_legendre[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Legendre polynomial P_n(2x - 1); scipy's eval_sh_legendre(n, x)."""
    return _legendre(n, 2.0 * x - 1.0)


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
    return 0.5772156649015329 + math.log(x) + total


@operation
def shichi[F: fp](x: F) -> tuple[F, F]:
    """The hyperbolic sine integral Shi and the hyperbolic cosine integral Chi, as the pair (Shi(x), Chi(x)): Shi is
    odd, Chi is even, Chi is -infinity at zero, and both are NaN at NaN (scipy shichi)."""
    ax = math.abs(x)
    small_shi = _shi_series(ax)
    small_chi = _chi_series(ax)
    half_ei = _half_ei_asymptotic(ax)
    half_e1 = 0.5 * exp1(ax)
    shi = small_shi if ax <= 88.0 else half_ei + half_e1
    chi = small_chi if ax <= 88.0 else half_ei - half_e1
    shi = math.where(ax == math.inf, math.inf, shi)
    chi = math.where(ax == math.inf, math.inf, chi)
    return -shi if x < 0.0 else shi, math.where(ax == 0.0, -math.inf, chi)


@operation
def shifted_chebyshev_polynomial_t[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_t: T_n(2x - 1), with torch's argument order."""
    return _chebyshev(n, 2.0 * x - 1.0, 1)


@operation
def shifted_chebyshev_polynomial_u[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_u: U_n(2x - 1), with torch's argument order."""
    return _chebyshev(n, 2.0 * x - 1.0, 2)


@operation
def shifted_chebyshev_polynomial_v[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_v: V_n(2x - 1), with torch's argument order."""
    return _chebyshev(n, 2.0 * x - 1.0, 3)


@operation
def shifted_chebyshev_polynomial_w[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_w: W_n(2x - 1), with torch's argument order."""
    return _chebyshev(n, 2.0 * x - 1.0, 4)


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
    return 0.5772156649015329 + math.log(x) + total


@kernel
def _ci_si_tail[F: fp](x: F) -> tuple[F, F]:
    """Ci(x) and Si(x) above 2.5, from E1(ix) = -Ci(x) + i (Si(x) - pi/2), where E1(ix) = e**-ix over t_0 and t_k = (2k
    + 1 + ix) minus (k + 1)**2 over t_(k+1) is evaluated backward from depth 60 in complex arithmetic."""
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
    -infinity at zero, and both are NaN at NaN (scipy sici)."""
    ax = math.abs(x)
    small_si = _si_series(ax)
    small_ci = _ci_series(ax)
    mid_ci, mid_si = _ci_si_tail(ax)
    far_ci, far_si = _ci_si_asymptotic(ax)
    si = small_si if ax <= 2.5 else mid_si if ax <= 40.0 else far_si
    ci = small_ci if ax <= 2.5 else mid_ci if ax <= 40.0 else far_ci
    si = math.where(ax == math.inf, 1.5707963267948966, si)
    ci = math.where(ax == math.inf, 0.0, ci)
    return -si if x < 0.0 else si, math.where(ax == 0.0, -math.inf, math.where(x == -math.inf, math.nan, ci))


@Predicate
@operation
def signbit[F: fp](x: F) -> u1:
    """True when the sign bit of x is set: a negative number, -0.0, and a NaN with its sign bit set."""
    return u1(math.copysign(1.0, x) < 0.0)


@Folded
@operation
def sinc[F: fp](x: F) -> F:
    """The normalized sinc, sin(pi x) / (pi x), with the value 1 at zero, as torch and NumPy have it.

    Integers other than zero give zero to the precision of sinpi."""
    return x * 0.0 + 1.0 if x == 0.0 else math.sinpi(x) / (3.141592653589793 * x)


@Pair
@operation
def sincos[F: fp](x: F) -> tuple[F, F]:
    """The sine and cosine of x in radians, as (sin(x), cos(x)); each follows its own function's accuracy."""
    return math.sin(x), math.cos(x)


@Pair
@operation
def sincospi[F: fp](x: F) -> tuple[F, F]:
    """The sine and the cosine of pi times x, as the pair (sinpi(x), cospi(x))."""
    return math.sinpi(x), math.cospi(x)


@Unary
@operation
def sindg[F: fp](x: F) -> F:
    """The sine of x degrees: exact 0, 1 and -1 at the multiples of 90 degrees; NaN and infinity give NaN."""
    sine, _, _, _ = _pi_trig(_half_turn_remainder(x))
    return _half_turn_sign(x) * sine


@Normalized
@operation
def softmax[E: fp](x: Tile[E], axis=-1) -> Tile[E]:
    """exp(x - max) over its sum along `axis`, of a float tile: the weights of each line, summing to one.

    A line with a NaN, with an infinity or of only minus infinities has no weights: every lane of it is NaN."""
    weights = exp(x - x.max(axis=axis, keepdims=True))
    return weights * (1.0 / weights.sum(axis=axis, keepdims=True))


@Unary
@operation
def spacing[F: fp](x: F) -> F:
    """The gap from |x| to the next float away from zero, negated when x < 0 (so -0.0 counts as non-negative, as in
    NumPy's spacing): the largest finite x gives infinity, since its next float is one. An infinite or NaN x gives NaN.
    """
    magnitude = math.abs(x)
    gap = math.nextafter(magnitude, math.inf) - magnitude
    return (-gap if x < 0.0 else gap) if x - x == 0.0 else x - x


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
    return (
        _li2_small(v)
        if v <= 0.5
        else 1.6449340668482264 - math.where(w > 0.0, math.log(v) * math.log(w), 0.0) - _li2_small(w)
    )


@Unary
@operation
def spence[F: fp](z: F) -> F:
    """The dilogarithm on the real axis, the integral of log(t) / (1 - t) from 1 to z, which is Li2(1 - z): pi**2 / 6 at
    zero, zero at one, and NaN below zero and at infinity (scipy spence)."""
    v = (z - 1.0) / z
    above = math.where(z == 1.0, 0.0, -_li2_pair(v, 1.0 / z) - 0.5 * math.log(z) * math.log(z))
    return math.where(
        (z < 0.0) or (z == math.inf),
        math.nan,
        above
        if z >= 1.0
        else _li2_small(1.0 - z)
        if z >= 0.5
        else math.where(
            z == 0.0, 1.6449340668482264, 1.6449340668482264 - math.log(1.0 - z) * math.log(z) - _li2_small(z)
        ),
    )


@operation
def sph_legendre_p[F: fp](n: i32 | int, m: i32 | int, theta: F) -> F:
    """The normalized associated Legendre function of scipy.special.sph_legendre_p: sqrt((2n + 1) / (4 pi) (n - |m|)! /
    (n + |m|)!) P_n^m(cos theta), zero for |m| > n."""
    count = theta * 0.0
    for _ in range(n):
        count = count + 1.0
    order = theta * 0.0
    for _ in range(m):
        order = order + 1.0
    for _ in range(-m):
        order = order + 1.0
    odd = math.floor(order * 0.5) * 2.0 != order
    sign = theta * 0.0 - 1.0 if odd else theta * 0.0 + 1.0
    ratio = math.exp(0.5 * (math.gammaln(count - order + 1.0) - math.gammaln(count + order + 1.0)))
    norm = math.sqrt((2.0 * count + 1.0) / 12.566370614359172) * ratio
    x = math.cos(theta)
    root = math.abs(math.sin(theta))
    mirrored = sign * _assoc_legendre_nonnegative(n, -m, x, root)
    value = norm * (mirrored if m < 0 else _assoc_legendre_nonnegative(n, m, x, root))
    return theta * 0.0 if order > count else value


@kernel
def var[E: fp](x: Tile[E], axis=-1, keepdims=False) -> Tile[E] | E:
    """NumPy's `var` of a float tile over `axis`: the mean square distance from the mean, divided by the count."""
    moved = x - x.mean(axis=axis, keepdims=True)
    return (moved * moved).mean(axis=axis, keepdims=keepdims)


@kernel
def std[E: fp](x: Tile[E], axis=-1, keepdims=False, eps=0.0) -> Tile[E] | E:
    """NumPy's `std` of a float tile over `axis`, `eps` added under the root as a layer norm adds it."""
    return sqrt(var(x, axis, keepdims) + eps)


@operation
def stdtr[F: fp](df: F, t: F) -> F:
    """The Student t cumulative distribution with df degrees of freedom at t, through the incomplete beta of
    df / (df + t**2), and NaN for a non-positive df (scipy stdtr)."""
    p = 0.5 * math.betainc(df * 0.5, df * 0.0 + 0.5, df / (df + t * t))
    return math.where(df <= 0.0, math.nan, 1.0 - p if t > 0.0 else p)


@operation
def stirling2[F: fp](n: F, k: F) -> F:
    """The Stirling number of the second kind S(n, k), the ways to split n items into k nonempty blocks, as
    scipy.special.stirling2 with exact=False: the alternating sum (1/k!) sum_j (-1)**(k - j) C(k, j) j**n, rounded to
    the nearest integer, since the value is one."""
    total = n * 0.0
    binom = n * 0.0 + 1.0
    index = n * 0.0
    sign = n * 0.0 - 1.0 if math.floor(k * 0.5) * 2.0 != k else n * 0.0 + 1.0
    for _ in range(171):
        power = (n * 0.0 + 1.0 if n == 0.0 else n * 0.0) if index == 0.0 else math.exp(n * math.log(index))
        total = total + sign * binom * power if index <= k else total
        binom = binom * (k - index) / (index + 1.0) if index < k else binom
        sign = -sign
        index = index + 1.0
    factorial = n * 0.0 + 1.0
    count = n * 0.0 + 1.0
    for _ in range(170):
        factorial = factorial * count if count <= k else factorial
        count = count + 1.0
    value = math.rint(total / factorial)
    integers = (_is_integer(n) > 0.0) and (_is_integer(k) > 0.0)
    zero = (n < 0.0) or (k < 0.0) or (k > n)
    return math.where(integers, n * 0.0 if zero else value, math.nan)


@Unary
@operation
def tandg[F: fp](x: F) -> F:
    """The tangent of x degrees, with the poles at odd multiples of 90 degrees given as plus infinity, as scipy's tandg
    gives them; NaN and infinity give NaN."""
    r = _half_turn_remainder(x)
    _, _, tangent, _ = _pi_trig(r)
    return math.where(math.abs(r) == 90.0, math.inf, tangent)


def truncated[F: fp](x: F, y: F) -> F:
    """The remainder of x by y with the quotient rounded toward zero, as C's fmod: the reduced |x| with the sign of x. A
    zero y, an infinite x or a NaN gives NaN; an infinite y gives x."""
    reduced, _ = partial_remainder(math.abs(x), math.abs(y))
    invalid = (y == 0.0) or math.isinf(x) or math.isnan(x) or math.isnan(y)
    return math.where(invalid, math.nan, math.copysign(reduced, x))


@operation
def uhadd(x: u32, y: u32) -> u32:
    """The unsigned average of x and y rounded down, without overflow, as CUDA's __uhadd."""
    return (x & y) + ((x ^ y) >> 1)


@operation
def umul24(x: u32, y: u32) -> u32:
    """The low 32 bits of the product of the low 24 bits of x and of y, as CUDA's __umul24."""
    return (x & 0xFFFFFF) * (y & 0xFFFFFF)


@operation
def usad(x: u32, y: u32, z: u32) -> u32:
    """|x - y| + z modulo 2**32 for unsigned integers, as CUDA's __usad."""
    return (x - y if x > y else y - x) + z


@operation
def _faddeeva_real[F: fp](a: F, b: F) -> F:
    """Re w(a + ib) for b >= 0 and any real a, by Weideman's N = 32 form (see the module docstring). Measured against
    the exact w on a in [-12, 12] and b in [1e-3, 16]: 3e-13 relative in float64."""
    shift = 4.75682846001088426687 + b
    denominator = shift * shift + a * a
    qr = shift / denominator
    qi = a / denominator
    zr = (4.75682846001088426687 - b) * qr - a * qi
    zi = (4.75682846001088426687 - b) * qi + a * qr
    pr = -1.3033481245090926e-12 + a * 0.0
    pi = a * 0.0
    pr, pi = 3.741034357970915e-12 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 8.030394123342998e-12 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -2.154362353454026e-11 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -5.544247434751948e-11 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 1.165823850551327e-10 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 4.153742283768118e-10 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -5.231022115795881e-10 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -3.208015220602109e-09 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 8.12488917405019e-10 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 2.3797556704926332e-08 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 2.2930439030891307e-08 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -1.481307891793793e-07 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -4.184076371185529e-07 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 4.255833137355632e-07 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 4.401531731530374e-06 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 6.821031944000645e-06 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -2.1409619201818262e-05 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -0.00013075449254609854 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = -0.0002453298027001812 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.0003925913607007896 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.004519541105349286 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.019006155784845477 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.05730440352983719 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.14060716226893785 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.2954445107150873 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.5460139720639342 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 0.9019254893648 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 1.3455441692345451 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 1.8256696296324813 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 2.2635372999002676 + pr * zr - pi * zi, pr * zi + pi * zr
    pr, pi = 2.572253408124569 + pr * zr - pi * zi, pr * zi + pi * zr
    squared_r = qr * qr - qi * qi
    squared_i = 2.0 * qr * qi
    return 2.0 * (pr * squared_r - pi * squared_i) + qr * 0.5641895835477563


@operation
def _level[F: fp](a: F, b: F, tr: F, ti: F, half: float) -> tuple[F, F]:
    """One level of the continued fraction: z - half / t for z = a + ib and t = tr + i ti. The quotient is scaled by
    the larger part of t, so a huge t does not overflow its square."""
    size = math.max(math.abs(tr), math.abs(ti))
    sr, si = tr / size, ti / size
    squared = (sr * sr + si * si) * size
    return a - half * sr / squared, b + half * si / squared


@operation
def _inverse_imaginary[F: fp](tr: F, ti: F) -> F:
    """Re (i / (sqrt(pi) t)) for t = tr + i ti, which is ti / (sqrt(pi) |t|**2), scaled as `_level` scales."""
    size = math.max(math.abs(tr), math.abs(ti))
    sr, si = tr / size, ti / size
    return si / (sr * sr + si * si) / size * 0.5641895835477563


@operation
def _faddeeva_far[F: fp](a: F, b: F) -> F:
    """Re w(a + ib) for b >= 0 and |a + ib| >= 16, by 8 levels of Laplace's continued fraction from the innermost (see
    the module docstring)."""
    tr, ti = _level(a, b, a, b, 4.0)
    tr, ti = _level(a, b, tr, ti, 3.5)
    tr, ti = _level(a, b, tr, ti, 3.0)
    tr, ti = _level(a, b, tr, ti, 2.5)
    tr, ti = _level(a, b, tr, ti, 2.0)
    tr, ti = _level(a, b, tr, ti, 1.5)
    tr, ti = _level(a, b, tr, ti, 1.0)
    tr, ti = _level(a, b, tr, ti, 0.5)
    return _inverse_imaginary(tr, ti)


@operation
def voigt_profile[F: fp](x: F, sigma: F, gamma: F) -> F:
    """The Voigt profile of scipy.special: Re w(z) / (sigma sqrt(2 pi)) with z = (x + i gamma) / (sigma sqrt(2))."""
    root_two = 1.4142135623730951
    normalization = sigma * 2.5066282746310002
    a = x / (sigma * root_two)
    b = gamma / (sigma * root_two)
    far = a * a + b * b >= 256.0
    upper = (_faddeeva_far(a, math.abs(b)) if far else _faddeeva_real(a, math.abs(b))) / normalization
    exponent = b * b - a * a
    head = sigma * 0.0 + 80.0 if exponent > 80.0 else exponent
    reflected = 2.0 * math.cos(2.0 * a * b) * math.exp(head) / normalization * math.exp(exponent - head)
    value = math.exp(-a * a) / normalization if b == 0.0 else reflected - upper if b < 0.0 else upper
    value = sigma * 0.0 if math.isinf(a) or math.isinf(b) else value
    denominator = x * x + gamma * gamma
    lorentz = x * 0.0 + math.inf if denominator == 0.0 else gamma / (3.141592653589793 * denominator)
    return lorentz if sigma == 0.0 else value


@operation
def vsads(a: i32, b: i32, c: i32) -> i32:
    """The sum of the absolute differences of the four signed bytes of a and b, plus c, modulo 2**32, as CUDA's
    __vsads4."""
    return (
        c
        + _absolute_difference((a << 24) >> 24, (b << 24) >> 24)
        + _absolute_difference((a << 16) >> 24, (b << 16) >> 24)
        + _absolute_difference((a << 8) >> 24, (b << 8) >> 24)
        + _absolute_difference(a >> 24, b >> 24)
    )


@operation
def vsadu(a: u32, b: u32, c: u32) -> u32:
    """The sum of the absolute differences of the four bytes of a and b, plus c, modulo 2**32, as CUDA's __vsadu4."""
    return (
        c
        + _absolute_difference(a & 255, b & 255)
        + _absolute_difference((a >> 8) & 255, (b >> 8) & 255)
        + _absolute_difference((a >> 16) & 255, (b >> 16) & 255)
        + _absolute_difference(a >> 24, b >> 24)
    )


@operation
def wrightomega[F: fp](x: F) -> F:
    """The Wright omega function, the real w > 0 with w + log(w) = x, as scipy.special.wrightomega for real x: zero at
    minus infinity, infinite at plus infinity, and omega(0) is the omega constant 0.5671432904097838."""
    w = x - math.log(x) if x > 1.5 else math.exp(x)
    for _ in range(8):
        w = w - w * (w + math.log(w) - x) / (w + 1.0)
    return x if x == math.inf else x * 0.0 if x == -math.inf else w


@Quotient
@operation
def xlog1py[F: fp](x: F, y: F) -> F:
    """x * log(1 + y), and zero where x is zero unless y is NaN, so 0 * log1p(-1) is 0 (scipy xlog1py)."""
    return math.where(math.isnan(y), math.nan, 0.0) if x == 0.0 else x * math.log1p(y)


@Quotient
@operation
def xlogy[F: fp](x: F, y: F) -> F:
    """x * log(y), and zero where x is zero unless y is NaN, so 0 * log(0) is 0 and 0 * log(inf) is 0 (scipy xlogy)."""
    return math.where(math.isnan(y), math.nan, 0.0) if x == 0.0 else x * math.log(y)


@operation
def _zetac_upper[F: fp](s: F) -> F:
    """zeta(s) - 1 for s > 1 without cancellation: the terms k**-s for k from 2 to 10 are summed directly, and the
    Hurwitz tail from 11 is added, so no two nearly equal numbers are subtracted."""
    total = s * 0.0
    base = s * 0.0 + 2.0
    for _ in range(9):
        total = total + math.exp(-s * math.log(base))
        base = base + 1.0
    return total + _zeta_shifted(s, base)


@operation
def _zeta_reflected[F: fp](s: F) -> F:
    """zeta(s) for s < 0 by the functional equation zeta(s) = 2**s pi**(s - 1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s).
    The sine reduces s / 2 to [-1/2, 1/2] exactly, so it is exactly zero at every even negative integer."""
    half = s * 0.5
    whole = math.rint(half)
    odd = math.floor(whole * 0.5) * 2.0 != whole
    sign = -(s * 0.0 + 1.0) if odd else s * 0.0 + 1.0
    sine = sign * math.sinpi(half - whole)
    one_minus = 1.0 - s
    log_power = s * 0.6931471805599453 + (s - 1.0) * 1.1447298858494002
    scale = (
        math.exp(log_power) * math.gamma(one_minus)
        if one_minus <= 34.0
        else math.exp(log_power + math.gammaln(one_minus))
    )
    return scale * sine * _zeta_shifted(one_minus, one_minus * 0.0 + 1.0)


@Unary
@operation
def zetac[F: fp](s: F) -> F:
    """The Riemann zeta function minus one, as scipy.special.zetac: zeta(s) - 1 for every real s except 1, where it is
    infinity; zero at +inf and NaN at -inf."""
    lower = _zeta_shifted(s, s * 0.0 + 1.0) - 1.0
    value = _zetac_upper(s) if s > 1.0 else lower if s >= 0.0 else _zeta_reflected(s) - 1.0
    value = s * 0.0 + math.inf if s == 1.0 else value
    return 1.0 / s if s == math.inf else value
