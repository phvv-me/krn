from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._length import _length


@operation
def norm4d[F: fp](a: F, b: F, c: F, d: F) -> F:
    """The Euclidean length of four values, scaled as `norm3d` scales three."""
    x, y, z, w = math.abs(a), math.abs(b), math.abs(c), math.abs(d)
    largest = math.fmax(math.fmax(x, y), math.fmax(z, w))
    endless = math.isinf(x) or math.isinf(y) or math.isinf(z) or math.isinf(w)
    p, q, r, s = x / largest, y / largest, z / largest, w / largest
    total = p * p + q * q + r * r + s * s
    return math.where(endless, math.inf, _length(largest, total, x + y + z + w))
