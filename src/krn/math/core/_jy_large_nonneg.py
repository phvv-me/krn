from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _cycles[F: fp](x: F) -> F:
    """The fraction f of a cycle of x: x / (2 pi) = k + f with k the nearest integer, to about 1e-10 cycles. The
    reciprocal 1 / (2 pi) is split into two float32 constants and x times it is a float pair (q_hi, q_err), so the
    integer part is removed before the fraction is formed and no large value is rounded in the fraction."""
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
    """J(nu, x) and Y(nu, x) for nu at least 0 (at most 255.5) and x above 300. The order is split as nu = mu + nl; the
    Hankel expansion gives the pairs at mu and mu + 1 (`_hankel_pair`), and the forward recurrences for J and for Y
    carry them to nu over the masked 256 possible steps. The recurrence for Y is stable at any order; the one for J is
    stable because nu < x throughout this domain. An overflowing Y stays infinite, as in the small-x route."""
    nl = math.floor(nu + 0.5)
    mu = nu - nl
    ja, ya = _hankel_pair(x, mu)
    jb, yb = _hankel_pair(x, mu + 1.0)
    two_over_x = 2.0 / x
    for k in range(1, 256):
        c = (mu + k) * two_over_x
        j_next = c * jb - ja
        y_next = math.where(math.abs(yb) == math.inf, c * yb, c * yb - ya)
        active = nl >= (k + 1)
        ja = math.where(active, jb, ja)
        jb = math.where(active, j_next, jb)
        ya = math.where(active, yb, ya)
        yb = math.where(active, y_next, yb)
    return math.where(nl >= 1.0, jb, ja), math.where(nl >= 1.0, yb, ya)
