from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _past[F: fp](leading: F, value: F) -> F:
    """`value`, what a recurrence reached at a finite x, with a NaN replaced by the infinity on the side of `leading`.

    Once 2 terms in a row are past the type the recurrence computes inf - inf. That happens where x is beyond every
    zero, so the polynomial is past the type too, with the sign of its leading term; `leading` is x**n or x by the
    parity of n, which has that sign."""
    return math.where(value != value, leading / 0.0, value)
