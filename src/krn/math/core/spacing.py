from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Unary
@operation
def spacing[F: fp](x: F) -> F:
    """The gap from |x| to the next float away from zero, negated when x < 0 (so -0.0 counts as non-negative, as in
    NumPy's spacing): the largest finite x gives infinity, since its next float is one. An infinite or NaN x gives
    NaN. A subnormal result is flushed to zero where the target flushes float32 subnormals (Apple)."""
    magnitude = math.abs(x)
    gap = math.nextafter(magnitude, math.inf) - magnitude
    return math.where(x - x == 0.0, math.where(x < 0.0, -gap, gap), x - x)  # x - x is 0 for each finite x, else NaN
