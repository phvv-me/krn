from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .gammainc import gammainc
from .gammaincc import gammaincc
from .gammaln import gammaln


@operation
def _gamma_invert[F: fp](a: F, y: F, lower: F) -> F:
    """The x with P(a, x) = y when `lower` is 1, or Q(a, x) = y when it is 0. The tail of the smaller of y and 1 - y is
    the one solved: 1 - y is exact from 0.5 up, and the function is flat near 1, where the large tail sits. Bisection on
    log(x) over the whole float range, from e**-745 to e**700, with a fixed count of halvings, so a root of 1e-30 is
    reached as well as one of 1e3; both functions are monotone, so the bisection never leaves the bracket. Two Newton
    steps in x then remove the resolution of log(x), which is the coarser of the two in float32."""
    small = y < 0.5
    target = math.where(small, y, 1.0 - y)
    tail = math.where(small, lower, 1.0 - lower)
    low = target * 0.0 - 745.0
    high = target * 0.0 + 700.0
    for _ in range(64):
        middle = (low + high) * 0.5
        x = math.exp(middle)
        mass = math.where(tail > 0.5, gammainc(a, x), gammaincc(a, x))
        below = math.where(tail > 0.5, mass < target, mass > target)
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    x = math.exp((low + high) * 0.5)
    for _ in range(2):
        mass = math.where(tail > 0.5, gammainc(a, x), gammaincc(a, x))
        density = math.exp((a - 1.0) * math.log(x) - x - gammaln(a))  # the derivative of P; Q has its negative
        x = math.where(x > 0.0, x - (2.0 * tail - 1.0) * (mass - target) / density, x)
    return x
