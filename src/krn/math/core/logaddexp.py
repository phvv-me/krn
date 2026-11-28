from ._base import Binary, fp, math, operation


@Binary
@operation
def logaddexp[F: fp](x: F, y: F) -> F:
    """log(e**x + e**y) without overflow: the larger operand plus log1p of e to the minus gap. Two infinities of one
    sign give that infinity, and a NaN operand gives NaN."""
    gap = x - y
    return x + math.log1p(math.exp(-gap)) if gap > 0.0 else y + math.log1p(math.exp(gap)) if gap <= 0.0 else x + y
