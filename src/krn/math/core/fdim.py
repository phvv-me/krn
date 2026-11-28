from ._base import Binary, fp, math, operation


@Binary
@operation
def fdim[F: fp](x: F, y: F) -> F:
    """The positive difference: x - y where x is above y, and +0 where it is not; a NaN operand gives NaN."""
    return x - y if x > y else math.where(x <= y, 0.0, x + y)
