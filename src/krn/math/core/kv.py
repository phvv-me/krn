from ._base import Binary, fp, i32, math, operation
from ._debye_pair import _debye_pair
from ._scaled_k_pair import _scaled_k_pair


@Binary
@operation
def kv[F: fp](v: F, x: F) -> F:
    """The modified Bessel function of the second kind of real order v, even in v: infinite at zero, zero at infinity,
    and NaN below zero (scipy kv)."""
    order = math.abs(v)
    one = math.abs(math.copysign(1.0, x))
    m0, e0, _, _ = _scaled_k_pair(x, v)
    safe = x if math.abs(x) < 1000.0 else one
    shift = math.floor(safe * 1.4426950408889634 + 0.5)
    r = -safe + shift * 0.693359375 + shift * -2.1219444005469058e-4
    value = math.ldexp(m0 * math.exp(r), (e0 - shift).to(i32))
    value = math.where(x == 0.0, math.inf, value)
    value = math.where(math.abs(x) >= 1000.0, 0.0, value)
    _, big_k = _debye_pair(x, order)
    value = big_k if order > 255.5 else value
    return math.where((x < 0.0) or (x != x), math.nan, value)
