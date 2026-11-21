from ... import math
from ..._internals.forms import Pair
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Pair
@operation
def modf[F: fp](x: F) -> tuple[F, F]:
    """The fractional and whole parts of x, as (fraction, whole), both with x's sign. An infinite x has a zero fraction
    and a NaN gives NaN in both parts."""
    whole = math.trunc(x)
    fraction = math.where(x - x == 0.0, x - whole, math.copysign(0.0, x))  # finite x, else an infinity's zero fraction
    return math.where(x != x, x, fraction), math.where(x != x, x, whole)
