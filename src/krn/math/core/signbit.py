from ... import math
from ..._internals.forms import Predicate
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ...types.numbers.integer import u1


@Predicate
@operation
def signbit[F: fp](x: F) -> u1:
    """True when the sign bit of x is set: a negative number, -0.0, and a NaN with its sign bit set."""
    return u1(math.copysign(1.0, x) < 0.0)
