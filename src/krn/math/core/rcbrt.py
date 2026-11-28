from ._base import Unary, fp, math, operation


@Unary
@operation
def rcbrt[F: fp](x: F) -> F:
    """The reciprocal of the cube root of x, with the sign of x: a zero gives an infinity and an infinity a zero."""
    return 1.0 / math.cbrt(x)
