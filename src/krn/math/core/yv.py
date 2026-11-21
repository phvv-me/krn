from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._jy_guarded import _jy_guarded


@Binary
@operation
def yv[F: fp](v: F, x: F) -> F:
    """The Bessel function of the second kind of real order v (scipy yv), for any positive x (the route of `jv`): -inf
    at zero (+inf at negative integer orders of odd magnitude, and a zero at the orders -(n + 1/2), the limit, where
    SciPy gives an infinity: owner, 2026-11-18), and above |v| = 255.5 at x up to |v| / 2 Debye's
    expansion, which is -inf where it leaves the float range (NaN beyond). It is NaN at negative x, and 0 at
    x = +infinity (the limit; scipy gives NaN there).

    Approximate, measured against mpmath over orders from -255.5 to 255.5 and x from 1e-3 to 3000: the error is at most
    3.6e-15 of the local amplitude on neon (float64) and 3.6e-6 on apple_m4 (float32), with the same float32 overflow of
    the reflection for a negative order as `jv`.
    """
    one = math.abs(math.copysign(1.0, x))
    _, y = _jy_guarded(one * v, one * x)
    # Y(-(n + 1/2), x) is (-1)**n J(n + 1/2, x), which is zero at x = 0 with that sign
    count = math.floor(0.0 - v)
    odd = count - 2.0 * math.floor(count * 0.5)
    half_order = (x == 0.0) and (v < 0.0) and (v - math.floor(v) == 0.5)
    return math.where(half_order, (1.0 - 2.0 * odd) * 0.0, y)
