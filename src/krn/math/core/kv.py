from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp
from ._debye_pair import _debye_pair
from ._scaled_k_pair import _scaled_k_pair


@Binary
@operation
def kv[F: fp](v: F, x: F) -> F:
    """The modified Bessel function of the second kind of real order v, even in v: infinite at zero, zero at infinity,
    and NaN below zero (scipy kv). Up to |v| = 255.5 the seeds K(mu) and K(mu + 1) at mu = |v| - nl, where nl is the
    nearest integer to |v|, come from Temme's series below 2, Steed's continued fraction up to 100 and
    the asymptotic series beyond. They are scaled by e**x, so the forward recurrence K(k+1) = K(k-1) + (2k / x) K(k),
    which is stable for K, runs without underflow; the mantissa carries a power-of-two exponent, and e**-x is applied
    once at the end, split as in kn.

    Approximate, measured on apple_m4 over a dense grid of float32 values: 11 ulp for x below 2 (Temme's series; the
    worst is order 1/2 at x = 2.4e-6, where the logarithm's rounding enters through mu log(x / 2)), 47 ulp for x from
    2 to 100 (Steed's continued fraction, worst at order 150, where the forward recurrence accumulates the rounding of
    its steps), and
    12 ulp above 100 (the asymptotic series). neon gives 14, 46 and 13 ulp. Float64 on neon agrees with scipy to 1.4e-13
    relative. Above |v| = 255.5 the value is Debye's expansion (`_debye_pair`), which is exactly 0 or infinity where the
    value leaves the float range; orders from 256 to 2048 agree with scipy to 1e-9 relative in float64 on neon.
    """
    order = math.abs(v)
    one = math.abs(math.copysign(1.0, x))
    m0, e0, _, _ = _scaled_k_pair(x, v)
    safe = math.where(math.abs(x) < 1000.0, x, one)
    shift = math.floor(safe * 1.4426950408889634 + 0.5)
    r = -safe + shift * 0.693359375 + shift * -2.1219444005469058e-4
    value = math.ldexp(m0 * math.exp(r), (e0 - shift).to(i32))
    value = math.where(x == 0.0, math.inf, value)
    value = math.where(math.abs(x) >= 1000.0, 0.0, value)
    _, big_k = _debye_pair(x, order)
    value = math.where(order > 255.5, big_k, value)
    return math.where((x < 0.0) or (x != x), math.nan, value)
