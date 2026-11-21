from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _carlson_rd[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RD(x, y, z) = (3/2) integral of dt / ((t + z) sqrt((t + x)(t + y)(t + z))) over [0, inf), for x, y >= 0
    and z > 0."""
    xt = x
    yt = y
    zt = z
    total = x * 0.0
    factor = x * 0.0 + 1.0
    for _ in range(12):
        sx = math.sqrt(xt)
        sy = math.sqrt(yt)
        sz = math.sqrt(zt)
        lam = sx * (sy + sz) + sy * sz
        total = total + factor / (sz * (zt + lam))
        factor = 0.25 * factor
        xt = 0.25 * (xt + lam)
        yt = 0.25 * (yt + lam)
        zt = 0.25 * (zt + lam)
    ave = 0.2 * (xt + yt + 3.0 * zt)
    dx = 1.0 - xt / ave
    dy = 1.0 - yt / ave
    dz = 1.0 - zt / ave
    ea = dx * dy
    eb = dz * dz
    ec = ea - eb
    ed = ea - 6.0 * eb
    ee = ed + ec + ec
    tail = factor * (
        1.0
        + ed * (-0.21428571428571427 + 0.10227272727272728 * ed - 0.17307692307692307 * dz * ee)
        + dz * (0.16666666666666666 * ee + dz * (-0.4090909090909091 * ec + dz * 0.11538461538461539 * ea))
    )
    return 3.0 * total + tail / (ave * math.sqrt(ave))
