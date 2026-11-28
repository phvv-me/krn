from ._base import Binary, fp, math, operation
from ._jy_guarded import _jy_guarded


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
