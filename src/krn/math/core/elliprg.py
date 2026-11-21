from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._carlson_rd import _carlson_rd
from ._carlson_rf import _carlson_rf


@operation
def elliprg[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RG(x, y, z) = (z RF(x, y, z) - (x - z)(y - z) RD(x, y, z) / 3 + sqrt(x y / z)) / 2, for x, y, z >= 0; a
    negative argument gives NaN. RG is symmetric, so a zero moves into the first slot, where the formula has no pole:
    RG(0, 0, z) = sqrt(z) / 2, and RG(0, 0, 0) = 0."""
    p = math.where(z > 0.0, z, math.where(x > 0.0, x, y))
    a = math.where(z > 0.0, x, z)
    b = math.where((z > 0.0) or (x > 0.0), y, z)
    value = 0.5 * (p * _carlson_rf(a, b, p) - (a - p) * (b - p) * _carlson_rd(a, b, p) / 3.0 + math.sqrt(a * b / p))
    rg = math.where((a == 0.0) and (b == 0.0), 0.5 * math.sqrt(p), value)
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), rg, math.nan)
