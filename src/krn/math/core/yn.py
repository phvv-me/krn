from ._base import Binary, fp, math, operation
from ._jy_large_nonneg import _jy_large_nonneg
from .y0 import y0
from .y1 import y1


@Binary
@operation
def yn[F: fp](n: F, x: F) -> F:
    """The Bessel function of the second kind of an integer order n, from -255 to 255: Y(-n) = (-1)**n Y(n), -infinity
    at zero, NaN below zero, and NaN for a non-integer order, where scipy keeps the integer part, and beyond order 255
    (scipy yn)."""
    order = math.abs(n)
    prev = y0(x)
    cur = y1(x)
    value = prev if order == 0.0 else cur
    for k in range(1, 256):
        nxt = (2 * k) / x * cur - math.where(math.abs(prev) == math.inf, 0.0, prev)
        value = nxt if order == k + 1 else value
        prev = cur
        cur = nxt
    _, large = _jy_large_nonneg(order, math.abs(x))
    value = large if x > 300.0 else value
    value = math.where(x == 0.0, -math.inf, value)
    odd = order - 2.0 * math.floor(order * 0.5) == 1.0
    value = (-value if odd else value) if n < 0.0 else value
    return math.where((x < 0.0) or (order > 255.0) or (order != math.floor(order)), math.nan, value)
