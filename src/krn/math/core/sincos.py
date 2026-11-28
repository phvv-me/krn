from ..._internals.forms import Pair
from ._base import fp, math, operation


@Pair
@operation
def sincos[F: fp](x: F) -> tuple[F, F]:
    """The sine and cosine of x in radians, as (sin(x), cos(x)); each follows its own function's accuracy."""
    return math.sin(x), math.cos(x)
