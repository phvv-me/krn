from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._carlson_rf import _carlson_rf


@operation
def elliprf[F: fp](x: F, y: F, z: F) -> F:
    """Carlson's RF(x, y, z), for x, y, z >= 0; a negative argument gives NaN, and the integral diverges to infinity
    when two of them are zero."""
    two_zero = ((x == 0.0) and (y == 0.0)) or ((x == 0.0) and (z == 0.0)) or ((y == 0.0) and (z == 0.0))
    value = math.where(two_zero, x * 0.0 + math.inf, _carlson_rf(x, y, z))
    return math.where((x >= 0.0) and (y >= 0.0) and (z >= 0.0), value, math.nan)
