from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def heaviside[F: fp](x: F, h0: F) -> F:
    """The step function: 0 below zero, 1 above it, and h0 at zero; a NaN x gives NaN."""
    return math.where(x < 0.0, 0.0, math.where(x > 0.0, 1.0, math.where(x == 0.0, h0, x)))
