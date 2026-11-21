from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Unary
@operation
def ellipe[F: fp](m: F) -> F:
    """The complete elliptic integral of the second kind E(m), for m <= 1 by the arithmetic-geometric mean with the
    Gauss sum: E = K (1 - sum of 2**(n-1) c_n**2); E(1) = 1, and NaN above one."""
    a = m * 0.0 + 1.0
    b = math.sqrt(1.0 - m)
    c = math.sqrt(m)
    total = 0.5 * c * c
    power = m * 0.0 + 1.0
    for _ in range(12):
        c = 0.5 * (a - b)
        total = total + power * c * c
        power = power * 2.0
        next_a = 0.5 * (a + b)
        b = math.sqrt(a * b)
        a = next_a
    k = 1.5707963267948966 / a
    return math.where(m < 1.0, k * (1.0 - total), math.where(m == 1.0, m * 0.0 + 1.0, math.nan))
