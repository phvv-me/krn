from ..._internals.forms import Pair
from ._base import fp, math, operation


@Pair
@operation
def modf[F: fp](x: F) -> tuple[F, F]:
    """The fractional and whole parts of x, as (fraction, whole), both with x's sign. An infinite x has a zero fraction
    and a NaN gives NaN in both parts."""
    whole = math.trunc(x)
    fraction = x - whole if x - x == 0.0 else math.copysign(0.0, x)
    return x if x != x else fraction, x if x != x else whole
