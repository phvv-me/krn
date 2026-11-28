from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def fdim[F: fp](x: F, y: F) -> F:
    """The positive difference: x - y where x is above y, and +0 where it is not; a NaN operand gives NaN."""
    return math.where(x > y, x - y, math.where(x <= y, 0.0, x + y))
