from ._base import Unary, fp, operation
from .functions import _exprel


@Unary
@operation
def exprel[F: fp](x: F) -> F:
    """(e**x - 1) / x, which tends to one at zero; infinity at positive infinity and zero at negative infinity."""
    return _exprel(x)
