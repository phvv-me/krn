from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def logaddexp[F: fp](x: F, y: F) -> F:
    """log(e**x + e**y) without overflow: the larger operand plus log1p of e to the minus gap. Two infinities of one
    sign give that infinity, and a NaN operand gives NaN."""
    gap = x - y
    return math.where(
        gap > 0.0, x + math.log1p(math.exp(-gap)), math.where(gap <= 0.0, y + math.log1p(math.exp(gap)), x + y)
    )
