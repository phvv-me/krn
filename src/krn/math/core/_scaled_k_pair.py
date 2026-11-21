from ... import math
from ...frontend.kernel import kernel
from ...types import i32
from ...types.numbers.floating import fp
from ._temme_gammas import _temme_gammas


@kernel
def _temme_pair[F: fp](x: F, mu: F) -> tuple[F, F]:
    """K(mu) and K(mu + 1), each times e**x, for 0 < x < 2 and |mu| at most 1/2, by Temme's series (Temme 1975; the
    layout of Numerical Recipes' bessik, written from the series). The argument mu log(x / 2) is split into an
    error-free
    pair with fma, and its exponential is e**hi (1 + lo), so the one rounding left is that of the logarithm itself. The
    sums run 25 terms, enough for x below 2 in float64."""
    gam1, gam2, gampl, gammi = _temme_gammas(mu)
    one = x * 0.0 + 1.0
    pimu = math.pi * mu
    fact = math.where(mu == 0.0, one, pimu / math.sin(pimu))
    d = -math.log(x * 0.5)
    e = mu * d
    e_lo = math.fma(mu, d, -e)
    fact2 = math.where(e == 0.0, one, math.sinh(e) / e)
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
    (the method of Temme and Steed, in the layout of Numerical Recipes' bessik, written from the method). The fraction
    runs at most 80 terms. The coefficient c grows like i!, so c and the chain of q values that multiplies it are kept
    under a common implicit scale, renormalized by 2**30 whenever c leaves [2**-30, 2**30]; the products c q(i) are
    unchanged by that scale. Once the increment delh has underflowed to exactly zero, s and h cannot change again, so
    the state is frozen there: the q chain keeps growing otherwise and overflows float32 (about term 70). The freeze is
    exact, and 80 terms reach the float64 rounding floor for x from 2 up (about 70 terms at x = 2)."""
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
        s = s + math.where(delh != 0.0, q * delh, one - one)
        big = math.abs(c) > 1073741824.0
        small = (math.abs(c) < 9.313225746154785e-10) & (c != 0.0)
        c = math.where(big, c * 9.313225746154785e-10, math.where(small, c * 1073741824.0, c))
        q1 = math.where(big, q1 * 1073741824.0, math.where(small, q1 * 9.313225746154785e-10, q1))
        q2 = math.where(big, q2 * 1073741824.0, math.where(small, q2 * 9.313225746154785e-10, q2))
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
    (m0, e0) and (m1, e1) with S = m 2**e. The seeds at mu = |v| - nl (|mu| at most 1/2, nl the integer nearest |v|)
    are Temme's series, Steed's continued fraction or the asymptotic series by the range of x, and the forward
    recurrence K(k+1) = K(k-1) + (2k / x) K(k) runs up to order nu + 1, renormalized by 2**60 as it grows. The seeds
    are scaled by e**x, so nothing underflows; the recurrence is stable for K."""
    order = math.abs(v)
    nl = math.floor(order + 0.5)
    mu = order - nl
    t0, t1 = _temme_pair(x, mu)
    c0, c1 = _steed_pair(x, mu)
    a0, a1 = _asymptotic_pair(x, mu)
    prev = math.where(x < 2.0, t0, math.where(x <= 100.0, c0, a0))
    cur = math.where(x < 2.0, t1, math.where(x <= 100.0, c1, a1))
    one = math.abs(math.copysign(1.0, x))
    s_max = math.where(math.abs(prev) > math.abs(cur), math.abs(prev), math.abs(cur))
    lg0 = math.floor(math.log2(math.where(s_max > 0.0, s_max, one)))
    lg0 = math.where(lg0 > 120.0, 120.0 * one, math.where(lg0 < -120.0, -120.0 * one, lg0))
    seed_scale = math.ldexp(one, (-lg0).to(i32))
    prev = prev * seed_scale
    cur = cur * seed_scale
    expo = lg0
    m0 = math.where(nl == 0.0, prev, cur)
    m1 = cur
    e0 = expo
    e1 = expo
    for k in range(1, 257):
        nxt = prev + (mu + k) * 2.0 / x * cur
        big = math.abs(nxt) > 1024.0
        lg = math.floor(math.log2(math.where(big, math.abs(nxt), one)))
        lg = math.where(lg > 120.0, 120.0 * one, math.where(lg < -120.0, -120.0 * one, lg))
        scale = math.ldexp(one, (-lg).to(i32))
        nxt = nxt * scale
        cur = cur * scale
        expo = expo + lg
        m0 = math.where(nl == k + 1, nxt, m0)
        e0 = math.where(nl == k + 1, expo, e0)
        m1 = math.where(nl == k, nxt, m1)
        e1 = math.where(nl == k, expo, e1)
        prev = cur
        cur = nxt
    return m0, e0, m1, e1
