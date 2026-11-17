"""The Airy functions Ai and Bi of `krn.math` and their derivatives, as scipy.special (airy, airye) and torch.special
(airy_ai). For x above 9.5 they are the Abramowitz and Stegun 10.4.59 to 10.4.62 asymptotic forms in zeta = 2/3 x**1.5,
with the terms built by recurrence; for 0.5 below x at most 9.5 they are the modified Bessel functions of order 1/3 and
2/3 of zeta (DLMF 9.6.2 and 9.6.6 and their derivatives) through the kv and iv of this package; for -2 at most x at most
0.5 they are the Maclaurin series of f and g (A&S 10.4.2 to 10.4.5); for x below -9.5 they are the A&S 10.4.60 to
10.4.63 forms in zeta. Between -9.5 and -2 they are the Bessel functions of the first kind of order 1/3 and 2/3 of zeta
(`krn.math.jv`), by DLMF 9.6.6."""

from krn import math
from krn._internals.operation import operation
from krn.frontend.kernel import kernel
from krn.types.numbers.floating import fp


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
    absolute: z**1.5 is the float pair p + d from sqrt(z) and its exact residual, and q = zeta / (2 pi) is the pair
    q_hi + q_err with 1/(3 pi) split into two float32 constants, so k = round(q_hi) and f = (q_hi - k) + q_err hold the
    fraction of a cycle to about 1e-10; the phase is 2 pi f - pi/4, with 2 pi split the same way. What remains is the
    float32 rounding of the phase itself."""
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
    zeta = 2/3 z**1.5 with z = -x (DLMF 9.6.6 and its derivatives): Ai(-z) = sqrt(z) (J(1/3) + J(-1/3)) / 3,
    Bi(-z) = sqrt(z/3) (J(-1/3) - J(1/3)), Ai'(-z) = z (J(2/3) - J(-2/3)) / 3 and
    Bi'(-z) = z (J(-2/3) + J(2/3)) / sqrt 3, all at zeta. The argument is clamped into the band, so the Bessel
    functions see a value in their domain, and NaN is passed through."""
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
def airy[F: fp](x: F) -> tuple[F, F, F, F]:
    """The Airy functions and their derivatives as the tuple (Ai(x), Ai'(x), Bi(x), Bi'(x)) (scipy airy), by the
    regions of the module docstring. At plus infinity the limits 0, 0, inf, inf are returned: scipy 1.18 gives NaN there
    for all four, which is the deviation this function makes on purpose, and at negative infinity the result is NaN.

    Approximate, measured against scipy.special.airy over x from -1e4 to 1e3: absolute error on apple_m4 in float32 of
    1e-7 (Ai, Bi) and 5e-6 (derivatives) below -1000, 1e-7 and 2e-6 from -1000 to -100, 2e-7 and 1e-6 from -100 to
    -9.5, 5e-7 for -2 to 0.5, and relative 1e-5 above 0.5 (the measured worst errors are 1.2e-8, 1.4e-6, 2.9e-8, 6.7e-7,
    3.9e-8, 4.5e-7, 8.6e-8, 3.3e-7, 2.5e-7 and 6.5e-6); on neon in float64, absolute 2e-15 for -2 to 0.5, 1e-12 for -100
    to -9.5, 3e-11 for -1000 to -100 and 1e-9 below -1000, where scipy's own error is the larger part (krn agrees with
    mpmath to 1e-15), and relative 1e-13 above 0.5. The phase of the oscillation is reduced exactly (zeta = 2/3 |x|**1.5
    is carried as a float pair, and 1/(3 pi) and 2 pi are split into float32 constants), so what remains in float32 is
    the rounding of the reduced phase itself: ulp(phase) / 2, about 1.2e-7 radians, times the amplitude of the
    oscillation |x|**(1/4) / sqrt(pi), which is the limit of the format.
    """
    return _airy_unscaled(x)


@operation
def airye[F: fp](x: F) -> tuple[F, F, F, F]:
    """The exponentially scaled Airy functions (Ai e**zeta, Ai' e**zeta, Bi e**-zeta, Bi' e**-zeta) with zeta = 2/3
    x**1.5 for x at least 0, and the unscaled values for x below 0 (scipy airye).

    Approximate, with the bounds of `airy` below 0.5 (scipy's airye is NaN for Ai and Ai' below zero, so the reference
    there is airy's own values), and relative 1e-5 above 0.5 on apple_m4 (the measured worst is 2.6e-6 in float32),
    relative 1e-13 above 0.5 on neon (the measured worst is 6.4e-14).
    """
    return _airy_scaled(x)


@operation
def airy_ai[F: fp](x: F) -> F:
    """The Airy function Ai(x) (torch airy_ai), the first component of `airy`.

    Approximate, with the bounds of `airy` for Ai.
    """
    ai, _, _, _ = _airy_unscaled(x)
    return ai
