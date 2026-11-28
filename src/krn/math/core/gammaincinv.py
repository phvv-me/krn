from ._base import Binary, fp, math, operation
from ._gamma_invert import _gamma_invert


@Binary
@operation
def gammaincinv[F: fp](a: F, y: F) -> F:
    """The x with P(a, x) = y, the inverse of gammainc in x, for a > 0 and 0 <= y <= 1: zero at y = 0 and infinity at y
    = 1. At a = 0 those two ends are kept, as scipy's, and any other argument gives NaN."""
    solved = _gamma_invert(a, y, a * 0.0 + 1.0)
    value = a * 0.0 if y == 0.0 else a * 0.0 + math.inf if y == 1.0 else solved
    ends = (y == 0.0) or (y == 1.0)
    return math.where((a >= 0.0) and (y >= 0.0) and (y <= 1.0) and ((a > 0.0) or ends), value, math.nan)
