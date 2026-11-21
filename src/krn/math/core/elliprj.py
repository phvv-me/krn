from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._carlson_rc import _carlson_rc


@operation
def _carlson_rj[F: fp](x: F, y: F, z: F, p: F) -> F:
    """Carlson's RJ(x, y, z, p) for x, y, z >= 0 and p > 0, by the duplication with RC for each correction term."""
    xt = x
    yt = y
    zt = z
    pt = p
    total = x * 0.0
    factor = x * 0.0 + 1.0
    for _ in range(12):
        sx = math.sqrt(xt)
        sy = math.sqrt(yt)
        sz = math.sqrt(zt)
        lam = sx * (sy + sz) + sy * sz
        root = pt * (sx + sy + sz) + sx * sy * sz
        alpha = root * root
        beta = pt * (pt + lam) * (pt + lam)
        total = total + factor * _carlson_rc(alpha, beta)
        factor = 0.25 * factor
        xt = 0.25 * (xt + lam)
        yt = 0.25 * (yt + lam)
        zt = 0.25 * (zt + lam)
        pt = 0.25 * (pt + lam)
    ave = 0.2 * (xt + yt + zt + 2.0 * pt)
    dx = 1.0 - xt / ave
    dy = 1.0 - yt / ave
    dz = 1.0 - zt / ave
    dp = 1.0 - pt / ave
    ea = dx * (dy + dz) + dy * dz
    eb = dx * dy * dz
    ec = dp * dp
    ed = ea - 3.0 * ec
    ee = eb + 2.0 * dp * (ea - ec)
    tail = factor * (
        1.0
        + ed * (-0.21428571428571427 + 0.13636363636363635 * ed - 0.10096153846153846 * ee)
        + eb * (0.3333333333333333 + dp * (-0.13636363636363635 + dp * 0.11538461538461539))
        + dp * ea * (0.3333333333333333 - dp * 0.13636363636363635)
        - 0.3333333333333333 * dp * ec
    )
    return 3.0 * total + tail / (ave * math.sqrt(ave))


@operation
def elliprj[F: fp](x: F, y: F, z: F, p: F) -> F:
    """Carlson's RJ(x, y, z, p), for x, y, z >= 0 and p > 0; a negative argument or p = 0 gives NaN, and the integral
    diverges to infinity when two of x, y, z are zero."""
    two_zero = ((x == 0.0) and (y == 0.0)) or ((x == 0.0) and (z == 0.0)) or ((y == 0.0) and (z == 0.0))
    value = math.where(two_zero, x * 0.0 + math.inf, _carlson_rj(x, y, z, p))
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0) and (p > 0.0), value, math.nan)
