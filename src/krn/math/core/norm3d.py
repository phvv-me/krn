from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._length import _length


@operation
def norm3d[F: fp](a: F, b: F, c: F) -> F:
    """The Euclidean length sqrt(a * a + b * b + c * c).

    The operands are scaled by the largest size, so no square overflows or underflows. An infinite operand gives
    infinity, even beside a NaN."""
    x, y, z = math.abs(a), math.abs(b), math.abs(c)
    largest = math.fmax(math.fmax(x, y), z)
    endless = math.isinf(x) or math.isinf(y) or math.isinf(z)
    p, q, r = x / largest, y / largest, z / largest
    return math.where(endless, math.inf, _length(largest, p * p + q * q + r * r, x + y + z))
