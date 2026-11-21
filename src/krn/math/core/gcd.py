from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types import Z


@Binary
@operation
def gcd[I: ℤ](a: I, b: I) -> I:
    """Greatest common divisor of |a| and |b| by Euclid's algorithm, of each element of a tile; gcd(0, 0) is 0. The
    loop has a fixed count of 96 passes, more than the steps any 64-bit pair needs, and a finished pair holds its
    value."""
    x = math.abs(a) + 0 * b  # each takes the shape of both, so a tile beside a scalar is a tile from the start
    y = math.abs(b) + 0 * a
    for _ in range(96):
        done = y == 0
        r = x % math.where(done, 1, y)
        x = math.where(done, x, y)
        y = math.where(done, 0, r)
    return math.abs(x)  # the least value of a signed type is its own negation, and leaves a remainder of either sign
