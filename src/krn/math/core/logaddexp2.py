from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def logaddexp2[F: fp](x: F, y: F) -> F:
    """log2(2**x + 2**y) without overflow, the base-two form of logaddexp: the larger operand plus log1p of two to the
    minus gap, over ln 2."""
    gap = x - y
    return math.where(
        gap > 0.0,
        x + math.log1p(math.exp2(-gap)) * 1.4426950408889634,
        math.where(gap <= 0.0, y + math.log1p(math.exp2(gap)) * 1.4426950408889634, x + y),
    )
