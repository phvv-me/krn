from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def rhypot[F: fp](x: F, y: F) -> F:
    """The reciprocal of sqrt(x * x + y * y), formed without overflow or underflow of the squares."""
    return 1.0 / math.hypot(x, y)
