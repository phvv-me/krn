from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._gamma_invert import _gamma_invert


@Binary
@operation
def gammainccinv[F: fp](a: F, y: F) -> F:
    """The x with Q(a, x) = y, the inverse of gammaincc in x, for a > 0 and 0 <= y <= 1: infinity at y = 0 and zero at
    y = 1. At a = 0 those two ends are kept, as scipy's, and any other argument gives NaN. Solved by _gamma_invert on
    the smaller of y and 1 - y. Measured against scipy float64 on the study's sample: 30 units in float64 on neon, and
    42 and 27 units in float32 on apple_m4 and neon."""
    solved = _gamma_invert(a, y, a * 0.0)
    value = math.where(y == 0.0, a * 0.0 + math.inf, math.where(y == 1.0, a * 0.0, solved))
    ends = (y == 0.0) or (y == 1.0)
    return math.where((a >= 0.0) and (y >= 0.0) and (y <= 1.0) and ((a > 0.0) or ends), value, math.nan)
