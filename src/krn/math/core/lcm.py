from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types import Z
from .gcd import gcd


@Binary
@operation
def lcm[I: ℤ](a: I, b: I) -> I:
    """Least common multiple of |a| and |b|, zero when either is zero, as NumPy gives it. A scalar form, as gcd."""
    divisor = gcd(a, b)
    return math.abs(a // math.where(divisor == 0, 1, divisor) * b)
