from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .where import where


@Unary
@operation
def relu[F: fp](x: F) -> F:
    """Max(x, 0); a NaN passes through."""
    return where(x < 0.0, 0.0, x)
