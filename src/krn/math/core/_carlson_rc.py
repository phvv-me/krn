from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _carlson_rc[F: fp](x: F, y: F) -> F:
    """Carlson's RC(x, y) = RF(x, y, y), for x >= 0 and y > 0."""
    xt = x
    yt = y
    for _ in range(12):
        lam = 2.0 * math.sqrt(xt) * math.sqrt(yt) + yt
        xt = 0.25 * (xt + lam)
        yt = 0.25 * (yt + lam)
    ave = (xt + 2.0 * yt) / 3.0
    s = (yt - ave) / ave
    return (1.0 + s * s * math.polyval(s, (0.3, 0.14285714285714285, 0.375, 0.4090909090909091))) / math.sqrt(ave)
