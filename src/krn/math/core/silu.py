from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .exp import exp


@Unary
@operation
def silu[F: fp](x: F) -> F:
    """X * sigmoid(x)."""
    return x / (1.0 + exp(-x))
