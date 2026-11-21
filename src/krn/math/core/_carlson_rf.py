from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _carlson_rf[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RF(x, y, z) = (1/2) integral of dt / sqrt((t + x)(t + y)(t + z)) over [0, inf), for x, y, z >= 0."""
    xt = x
    yt = y
    zt = z
    for _ in range(12):
        sx = math.sqrt(xt)
        sy = math.sqrt(yt)
        sz = math.sqrt(zt)
        lam = sx * (sy + sz) + sy * sz
        xt = 0.25 * (xt + lam)
        yt = 0.25 * (yt + lam)
        zt = 0.25 * (zt + lam)
    ave = (xt + yt + zt) / 3.0
    dx = 1.0 - xt / ave
    dy = 1.0 - yt / ave
    dz = 1.0 - zt / ave
    e2 = dx * dy - dz * dz
    e3 = dx * dy * dz
    return (
        1.0 + (0.041666666666666664 * e2 - 0.1 - 0.06818181818181818 * e3) * e2 + 0.07142857142857142 * e3
    ) / math.sqrt(ave)
