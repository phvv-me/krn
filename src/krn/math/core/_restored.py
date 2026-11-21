from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _restored[F: fp](value: F, scaled: F) -> F:
    """`value` times 2**scaled, the power of two a recurrence divided its terms by.

    The product is taken in 2 steps, so a value that is back inside the type is exact and one past it is the
    infinity of its sign. A zero stays zero."""
    half = math.exp2(scaled * 0.5)
    return math.where(value == 0.0, value, value * half * half)
