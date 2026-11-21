from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._jy_large_nonneg import _jy_large_nonneg
from .y0 import y0
from .y1 import y1


@Binary
@operation
def yn[F: fp](n: F, x: F) -> F:
    """The Bessel function of the second kind of an integer order n, from -255 to 255: Y(-n) = (-1)**n Y(n), -infinity
    at zero, NaN below zero, and NaN for a non-integer order, where scipy keeps the integer part, and beyond order 255
    (scipy yn). The forward recurrence Y(k+1) = (2k / x) Y(k) - Y(k-1) runs from Y0 and Y1, which is stable for Y since
    Y grows with its order. Once Y(k-1) has overflowed to -infinity it is dropped from the difference, since Y(k+1) is
    -infinity as well and the subtraction would give NaN. Beyond x = 300 the value comes from the Hankel expansion with
    forward recurrences in the order (the route of `jv`): the recurrence from Y0 and Y1 drifts to 5e-10 relative in
    float64 there, the same drift as scipy's yn, while the Hankel route is within 6e-11 of mpmath at the worst grid
    points (5.6e-13 at order 100, x = 2298).

    Approximate, measured on apple_m4 over a dense grid of float32 values: within the larger of 2e-6 absolute (where
    the value is below 1 in magnitude; 1.1e-6 measured on neon) and 52 ulp (51 measured on apple_m4 at order 150, the
    error growing with the order as the forward recurrence accumulates rounding).
    """
    order = math.abs(n)
    prev = y0(x)
    cur = y1(x)
    value = math.where(order == 0.0, prev, cur)
    for k in range(1, 256):
        nxt = (2 * k) / x * cur - math.where(math.abs(prev) == math.inf, 0.0, prev)
        value = math.where(order == k + 1, nxt, value)
        prev = cur
        cur = nxt
    _, large = _jy_large_nonneg(order, math.abs(x))
    value = math.where(x > 300.0, large, value)
    value = math.where(x == 0.0, -math.inf, value)
    odd = order - 2.0 * math.floor(order * 0.5) == 1.0
    value = math.where(n < 0.0, math.where(odd, -value, value), value)
    return math.where((x < 0.0) or (order > 255.0) or (order != math.floor(order)), math.nan, value)
