from ._base import Unary, fp, operation
from .exp import exp


@Unary
@operation
def silu[F: fp](x: F) -> F:
    """X * sigmoid(x)."""
    return x / (1.0 + exp(-x))
