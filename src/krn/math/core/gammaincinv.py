from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._gamma_invert import _gamma_invert


@Binary
@operation
def gammaincinv[F: fp](a: F, y: F) -> F:
    """The x with P(a, x) = y, the inverse of gammainc in x, for a > 0 and 0 <= y <= 1: zero at y = 0 and infinity at
    y = 1. At a = 0 those two ends are kept, as scipy's, and any other argument gives NaN. Solved by _gamma_invert on
    the smaller of y and 1 - y. Measured against scipy float64 on the study's sample: 53 units in float64 on neon, and
    27 and 7 units in float32 on apple_m4 and neon."""
    solved = _gamma_invert(a, y, a * 0.0 + 1.0)
    value = math.where(y == 0.0, a * 0.0, math.where(y == 1.0, a * 0.0 + math.inf, solved))
    ends = (y == 0.0) or (y == 1.0)
    return math.where((a >= 0.0) and (y >= 0.0) and (y <= 1.0) and ((a > 0.0) or ends), value, math.nan)
