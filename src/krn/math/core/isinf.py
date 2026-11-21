from ..._internals.forms import Predicate
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ...types.numbers.integer import u1


@Predicate
@operation
def isinf[F: fp](x: F) -> u1:
    """True for an infinite x, of either sign; a NaN is not infinite."""
    return u1(x - x != 0.0 and x == x)  # x - x is NaN for an infinity, and 0 for every finite x
