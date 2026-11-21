from ... import math
from ..._internals.forms import Quotient
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Quotient
@operation
def float_power[F: fp](x: F, y: F) -> F:
    """x to the power y in the operands' float type. NumPy's float_power computes in float64 for every input; krn keeps
    the operand type, so an f64 result on a target without f64 is refused by name rather than emulated."""
    return math.pow(x, y)
