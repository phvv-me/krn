from ..._internals.forms import Pair
from ._base import fp, math, operation


@Pair
@operation
def sincospi[F: fp](x: F) -> tuple[F, F]:
    """The sine and the cosine of pi times x, as the pair (sinpi(x), cospi(x))."""
    return math.sinpi(x), math.cospi(x)
