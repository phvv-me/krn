from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Unary
@operation
def logit[F: fp](p: F) -> F:
    """log(p / (1 - p)), the inverse of expit: minus infinity at zero, infinity at one, NaN outside [0, 1]. Each side
    of one half is a log1p of a ratio, so the value keeps its digits near zero. Measured on apple_m4 in float32 against
    scipy float64: max relative error 2.1e-7 on [0, 1] (the test asserts 5e-7 relative, with an absolute floor of
    1e-6)."""
    return math.where(p < 0.5, -math.log1p((1.0 - 2.0 * p) / p), math.log1p((2.0 * p - 1.0) / (1.0 - p)))
