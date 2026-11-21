from ... import math
from ..._internals.forms import Pair
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Pair
@operation
def sincos[F: fp](x: F) -> tuple[F, F]:
    """The sine and cosine of x in radians, as (sin(x), cos(x)); each follows its own function's accuracy."""
    return math.sin(x), math.cos(x)
