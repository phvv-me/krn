from ._base import fp, kernel, math
from ._jy_large_nonneg import _jy_large_nonneg
from ._temme_gammas import _temme_gammas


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
