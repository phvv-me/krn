from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .abs import abs
from .exp import exp
from .log1p import log1p
from .where import where


@Unary
@operation
def softplus[F: fp](x: F) -> F:
    """Log(1 + e^x), computed as max(x, 0) + log1p(e^-|x|), so the exponential never overflows."""
    return where(x > 0.0, x, 0.0) + log1p(exp(-abs(x)))
