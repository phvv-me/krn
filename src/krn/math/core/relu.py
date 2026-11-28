from ._base import Unary, fp, operation
from .where import where


@Unary
@operation
def relu[F: fp](x: F) -> F:
    """Max(x, 0); a NaN passes through."""
    return where(x < 0.0, 0.0, x)
