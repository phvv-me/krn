from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._carlson_rd import _carlson_rd


@operation
def elliprd[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RD(x, y, z), for x, y, z >= 0; a negative argument gives NaN, and the integral diverges to infinity at
    z = 0 and at x = y = 0."""
    diverges = (z == 0.0) or ((x == 0.0) and (y == 0.0))
    value = math.where(diverges, x * 0.0 + math.inf, _carlson_rd(x, y, z))
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), value, math.nan)
