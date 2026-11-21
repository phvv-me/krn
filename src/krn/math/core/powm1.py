from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def powm1[F: fp](x: F, y: F) -> F:
    """x**y - 1, accurate when x is near one: expm1 of y * log(x), for x >= 0; any other x gives NaN. At x = 0 it is -1
    for a positive y, 0 for y = 0 and infinity for a negative y, as scipy's."""
    value = math.where(y == 0.0, x * 0.0, math.expm1(y * math.log(x)))
    return math.where(x >= 0.0, value, math.nan)
