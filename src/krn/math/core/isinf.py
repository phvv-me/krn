from ..._internals.forms import Predicate
from ...types.numbers.integer import u1
from ._base import fp, operation


@Predicate
@operation
def isinf[F: fp](x: F) -> u1:
    """True for an infinite x, of either sign; a NaN is not infinite."""
    return u1(x - x != 0.0 and x == x)
