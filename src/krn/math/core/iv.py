from ._base import Binary, fp, i32, math, operation
from ._debye_pair import _debye_pair
from ._scaled_k_pair import _scaled_k_pair


@Binary
@operation
def iv[F: fp](v: F, x: F) -> F:
    """The modified Bessel function of the first kind of real order v, even-or-odd in x as scipy gives it: for integer
    order I(-x) = (-1)**v I(x) and NaN for a non-integer order at negative x, zero at zero for v above zero, infinite at
    zero for a negative non-integer v, 1 at zero for v zero, NaN at infinity, and I(-v) = I(v) + (2 / pi) sin(v pi) K(v)
    for negative v (scipy iv)."""
    order = math.abs(v)
    ax = math.abs(x)
    one = math.abs(math.copysign(1.0, x))
    m0, e0, m1, e1 = _scaled_k_pair(ax, v)
    ratio = ax * 0.0
    for j in range(1, 301):
        ratio = 1.0 / (2.0 * (order + (301 - j)) / ax + ratio)
    top = e0 if e0 > e1 else e1
    dm = math.ldexp(m1, (e1 - top).to(i32)) + ratio * math.ldexp(m0, (e0 - top).to(i32))
    safe = ax if ax < 1000.0 else one
    shift = math.floor(safe * 1.4426950408889634 + 0.5)
    rp = safe - shift * 0.693359375 + shift * 2.1219444005469058e-4
    pos = math.ldexp(math.exp(rp) / (ax * dm), (shift - top).to(i32))
    nl = math.floor(order + 0.5)
    mu = order - nl
    parity = nl - 2.0 * math.floor(nl * 0.5)
    sign = one - 2.0 * parity
    term = math.ldexp((2.0 / math.pi) * sign * math.sin(math.pi * mu) * m0 * math.exp(-rp), (e0 - shift).to(i32))
    value = pos + term if v < 0.0 else pos
    value = math.where(ax >= 1000.0, math.inf, value)
    big_i, big_k = _debye_pair(ax, order)
    big_term = math.where(mu == 0.0, 0.0, (2.0 / math.pi) * sign * math.sin(math.pi * mu) * big_k)
    value = (big_i + big_term if v < 0.0 else big_i) if order > 255.5 else value
    nonint = order != math.floor(order)
    at_zero = one if order == 0.0 else math.where(v < 0.0, math.where(nonint, math.inf, 0.0), 0.0)
    value = at_zero if ax == 0.0 else value
    value = math.where(nonint, math.nan, sign * value) if x < 0.0 else value
    return math.where(x != x, math.nan, value)
