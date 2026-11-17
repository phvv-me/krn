"""The Bessel functions of the first and second kind of real order, J(v, x) and Y(v, x), of `krn.math` (scipy jv and
yv), for |v| at most 255.5 and any positive x. The order is reduced to mu = v - nl with |mu| at most 1/2 (nl
the nearest integer). At mu, Y comes from Temme's series below x = 2 (Temme 1975, with gam1 and gam2 of
`_temme_gammas`) and from Steed's continued fraction above, evaluated in complex arithmetic at z = -i x. The ratios
J(k + 1) / J(k) come from the downward recurrence started 400 orders above mu, where J is positive, so the sign of J at
mu is known. Y rises from mu to nu by the forward recurrence, which is stable for Y, and J at nu follows from the
Wronskian J(nu) = (2 / (pi x)) / (r_nu Y(nu) - Y(nu + 1)) with r_nu = J(nu + 1) / J(nu), so no product of ratios is
formed and no quantity divides by a J that vanishes (a zero of J(k) for k below nu makes its ratio infinite, which is
never multiplied). The reflections J(-a) = cos(a pi) J(a) - sin(a pi) Y(a) and Y(-a) = sin(a pi) J(a) + cos(a pi) Y(a)
give negative orders (DLMF 10.4.6)."""

from krn import math
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.frontend.kernel import kernel
from krn.math.bessel import _jy_large_nonneg, _temme_gammas
from krn.types import f32

from .._internals.forms import Binary
from ..types.numbers.floating import fp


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
    continued fraction. A ratio is infinite where its lower order vanishes, and the recurrence turns that into a zero
    one order down, so no product of ratios is formed. The sign of J(mu) is the product of the signs of the 400 ratios
    above it, where J is positive since that order exceeds x."""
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
    """Y(mu, x) and Y(mu + 1, x) for |mu| at most 1/2 and x above 0. Below x = 2 they are Temme's pair. From x = 2 the
    complex continued fraction gives p + i q = H' / H, and with f = J' / J = mu / x - r_mu the Wronskian gives
    J = sign sqrt(w q) |s| / sqrt(1 + q**2 s**2) and Y = sign sgn(s) sqrt(w / q) / sqrt(1 + q**2 s**2), where
    w = 2 / (pi x) and s = 1 / (p - f). The reciprocal s is finite where J vanishes (there r_mu is infinite and 1 / inf
    is a signed zero), so Y is finite at every zero of J. Y(mu + 1) = (mu / x) Y - Y', with Y' = q J + p Y."""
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
    """J(nu, x) and Y(nu, x) for nu at least 0 and 0 < x at most 300 with nu at most 255.5. The order is split as
    nu = mu + nl. Y(mu) and Y(mu + 1) come from `_jy_at_mu`, and the forward recurrence Y(k + 1) = 2 k / x Y(k) -
    Y(k - 1) carries the pair to (Y(nu), Y(nu + 1)), guarded so that an overflowing Y stays infinite instead of making
    inf - inf.
    J(nu) is the Wronskian J(nu) = w / (r_nu Y(nu) - Y(nu + 1)) with r_nu = J(nu + 1) / J(nu) from the chain, which is
    zero where J(nu) vanishes, and a Y that has overflowed means J has underflowed, so J is zero there."""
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
def _jy_real[F: fp](v: F, x: F) -> tuple[F, F]:
    """J(v, x) and Y(v, x) for |v| at most 255.5 and any positive x. The magnitude a = |v| gives (J(a), Y(a)); for
    negative v the reflections J(-a) = cos(a pi) J(a) - sin(a pi) Y(a) and Y(-a) = sin(a pi) J(a) + cos(a pi) Y(a)
    apply, with sin(a pi) and cos(a pi) taken from the nearest integer n of a (their signs by parity) and the remainder
    a - n, which keeps them exact at integer and half-integer orders."""
    one = math.abs(math.copysign(1.0, x))
    zero = one * 0.0
    a = math.abs(v)
    jp, yp = _jy_nonneg(a, x)
    n = math.floor(a + 0.5)
    rem = a - n
    sgn = one - 2.0 * (n - 2.0 * math.floor(n * 0.5))
    sinp = sgn * math.sin(math.pi * rem)
    half = math.abs(rem) == 0.5
    cosp = sgn * math.cos(math.pi * rem)
    j_neg = math.where(half, zero, cosp * jp) - sinp * yp
    y_neg = sinp * jp + math.where(half, zero, cosp * yp)
    negative = v < 0.0
    return math.where(negative, j_neg, jp), math.where(negative, y_neg, yp)


@kernel
def _jy_guarded[F: fp](v: F, x: F) -> tuple[F, F]:
    """J(v, x) and Y(v, x) with the domain and the special values. NaN for a NaN argument, for |v| above 255.5, and for
    x below zero except J at an integer order, where J(v, -x) = (-1)**v J(v, x) and Y is NaN. J and Y are zero at
    x = +infinity (the limits; scipy gives NaN there). At x = 0, J is 1 at order 0, 0 above 0, zero with the sign of
    (-1)**n at a negative integer order -n, and infinite at other negative orders; Y is
    -infinity, except at a negative integer order -n, where it is (-1)**n times minus infinity."""
    one = math.abs(math.copysign(1.0, x))
    zero = one * 0.0
    nan = math.nan
    xa = math.abs(x)
    xin = math.where(xa > 0.0, xa, one)
    vin = math.where(math.abs(v) <= 255.5, v, zero + 0.5)
    j, y = _jy_real(vin, xin)
    isint = v == math.floor(v)
    sgn_v = one - 2.0 * (v - 2.0 * math.floor(v * 0.5))
    j_zero = math.where(v == 0.0, one, math.where(v > 0.0, zero, math.where(isint, sgn_v * zero, math.inf)))
    y_zero = math.where(isint, math.where(v < 0.0, sgn_v * -math.inf, -math.inf), -math.inf)
    j_finite = math.where(x > 0.0, j, math.where(x == 0.0, j_zero, math.where(isint, sgn_v * j, nan)))
    y_finite = math.where(x > 0.0, y, math.where(x == 0.0, y_zero, nan))
    j_out = math.where(
        x != x,
        nan,
        math.where(
            v != v,
            nan,
            math.where(math.abs(v) > 255.5, nan, math.where(x == math.inf, zero, j_finite)),
        ),
    )
    y_out = math.where(
        x != x,
        nan,
        math.where(
            v != v,
            nan,
            math.where(math.abs(v) > 255.5, nan, math.where(x == math.inf, zero, y_finite)),
        ),
    )
    return j_out, y_out


@Binary
@operation
def jv[F: fp](v: F, x: F) -> F:
    """The Bessel function of the first kind of real order v (scipy jv), for |v| at most 255.5 and any positive x: the
    order recurrence and the Temme and Steed route up to x = 300, and the Hankel expansion with forward recurrences
    beyond. It is NaN beyond the order domain, at NaN, and at negative x except for integer v, where
    J(v, -x) = (-1)**v J(v, x). At x = +infinity it is 0 (the limit; scipy gives NaN there).

    Approximate, measured against mpmath over orders from -255.5 to 255.5 and x from 1e-3 to 3000: the error is at most
    3.6e-15 of the local amplitude sqrt(J**2 + Y**2) on neon (float64, the large-x part at 3.6e-15 as well) and 3.6e-6
    on apple_m4 (float32). In float32 the reflection for a negative order needs Y(|v|, x), which overflows past the
    float32 range, so J(-40.1, 3) is not representable there (its value is 2.7e38).
    """
    one = math.abs(math.copysign(1.0, x))
    j, _ = _jy_guarded(one * v, one * x)
    return j


@specialize(jv, Target, operands=frozenset({F16}))
def _jv_half[F: fp](v: F, x: F) -> F:
    """Half precision computed in float32 and rounded once: the recurrences lose the digits a half cannot hold."""
    return jv(v.to(f32), x.to(f32)).to(v.dtype)


@Binary
@operation
def yv[F: fp](v: F, x: F) -> F:
    """The Bessel function of the second kind of real order v (scipy yv), for |v| at most 255.5 and any positive x (the
    route of `jv`): -inf at zero (+inf at negative integer orders of odd magnitude), NaN beyond the order domain and at
    negative x, and 0 at x = +infinity (the limit; scipy gives NaN there).

    Approximate, measured against mpmath over orders from -255.5 to 255.5 and x from 1e-3 to 3000: the error is at most
    3.6e-15 of the local amplitude on neon (float64) and 3.6e-6 on apple_m4 (float32), with the same float32 overflow of
    the reflection for a negative order as `jv`.
    """
    one = math.abs(math.copysign(1.0, x))
    _, y = _jy_guarded(one * v, one * x)
    return y


@specialize(yv, Target, operands=frozenset({F16}))
def _yv_half[F: fp](v: F, x: F) -> F:
    """Half precision computed in float32 and rounded once: the recurrences lose the digits a half cannot hold."""
    return yv(v.to(f32), x.to(f32)).to(v.dtype)
