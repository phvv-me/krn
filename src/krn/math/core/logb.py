from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def logb[F: fp](x: F) -> F:
    """The unbiased exponent of x as a float: floor(log2 |x|). Zero gives minus infinity, infinity gives infinity and
    NaN gives NaN, as C's logb does."""
    _, exponent = math.frexp(x)
    return math.where(x == 0.0, x * 0.0 - math.inf, math.where(math.isfinite(x), (exponent - 1).to(x.dtype), x * x))
