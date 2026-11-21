from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Unary
@operation
def log_expit[F: fp](x: F) -> F:
    """log(expit(x)) = -softplus(-x), finite for every finite x, so the far lower tail keeps its digits. Measured on
    apple_m4 in float32 against scipy float64: max relative error 1.8e-7 (the test asserts 5e-7 relative, with an
    absolute floor of 1e-6)."""
    return -math.softplus(-x)
