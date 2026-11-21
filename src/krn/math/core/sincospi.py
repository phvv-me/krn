from ... import math
from ..._internals.forms import Pair
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Pair
@operation
def sincospi[F: fp](x: F) -> tuple[F, F]:
    """The sine and the cosine of pi times x, as the pair (sinpi(x), cospi(x))."""
    return math.sinpi(x), math.cospi(x)
