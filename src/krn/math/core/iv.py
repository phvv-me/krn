from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._debye_pair import _debye_pair
from ._scaled_k_pair import _scaled_k_pair


@Binary
@operation
def iv[F: fp](v: F, x: F) -> F:
    """The modified Bessel function of the first kind of real order v, even-or-odd in x as scipy gives it: for integer
    order I(-x) = (-1)**v I(x) and NaN for a non-integer order at negative x, zero at zero for v above zero, infinite at
    zero for a negative non-integer v, 1 at zero for v zero, NaN at infinity, and I(-v) = I(v) + (2 / pi) sin(v pi) K(v)
    for negative v (scipy iv). Computed as in kv, with the Wronskian I(nu) K(nu + 1) + I(nu + 1) K(nu) = 1 / x: the
    ratio I(nu + 1) / I(nu) comes from its continued fraction, evaluated backward for 300 terms, and I(nu) follows from
    the scaled K values of kv. For |v| at most 255.5 the value overflows to infinity past the float range (from about
    709 in float64 and 89 in float32), and it is infinite from |x| = 1000 on. Above 255.5 it is Debye's expansion
    (`_debye_pair`), which is exactly 0 or infinity where the value leaves the float range.

    Approximate, measured on apple_m4 over a dense grid of float32 values: 22 ulp for |x| below 2 (the worst at order
    -1/2, x = 1e-20; neon 11 ulp), 37 ulp for 2 to 100 (worst at order 150), 19 ulp for 100 to 300, and 6 ulp at
    negative x (neon 5). Float64 on neon agrees with scipy to 1.9e-13 relative below 300, and to 1.5e-15 for x from 301
    to 1500 (checked against mpmath as well; the order-255.5 case needed the forward loop of `_scaled_k_pair` to run
    through order 256). Orders from 256 to 2048 agree with scipy to 1e-9 relative in float64 on neon, for x from 0 to
    3000.
    """
    order = math.abs(v)
    ax = math.abs(x)
    one = math.abs(math.copysign(1.0, x))
    m0, e0, m1, e1 = _scaled_k_pair(ax, v)
    ratio = ax * 0.0
    for j in range(1, 301):
        ratio = 1.0 / (2.0 * (order + (301 - j)) / ax + ratio)
    top = math.where(e0 > e1, e0, e1)
    dm = math.ldexp(m1, (e1 - top).to(i32)) + ratio * math.ldexp(m0, (e0 - top).to(i32))
    safe = math.where(ax < 1000.0, ax, one)
    shift = math.floor(safe * 1.4426950408889634 + 0.5)
    rp = safe - shift * 0.693359375 + shift * 2.1219444005469058e-4
    pos = math.ldexp(math.exp(rp) / (ax * dm), (shift - top).to(i32))
    nl = math.floor(order + 0.5)
    mu = order - nl
    parity = nl - 2.0 * math.floor(nl * 0.5)
    sign = one - 2.0 * parity
    term = math.ldexp((2.0 / math.pi) * sign * math.sin(math.pi * mu) * m0 * math.exp(-rp), (e0 - shift).to(i32))
    value = math.where(v < 0.0, pos + term, pos)
    value = math.where(ax >= 1000.0, math.inf, value)
    big_i, big_k = _debye_pair(ax, order)
    big_term = math.where(mu == 0.0, 0.0, (2.0 / math.pi) * sign * math.sin(math.pi * mu) * big_k)
    value = math.where(order > 255.5, math.where(v < 0.0, big_i + big_term, big_i), value)
    nonint = order != math.floor(order)
    at_zero = math.where(order == 0.0, one, math.where(v < 0.0, math.where(nonint, math.inf, 0.0), 0.0))
    value = math.where(ax == 0.0, at_zero, value)
    value = math.where(x < 0.0, math.where(nonint, math.nan, sign * value), value)
    return math.where(x != x, math.nan, value)
