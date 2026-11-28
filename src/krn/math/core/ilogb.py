from ... import math
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp


@operation
def ilogb[F: fp](x: F) -> i32:
    """The unbiased exponent of x as an integer: floor(log2 |x|) for a finite nonzero x. Zero gives INT_MIN, and
    infinity and NaN give INT_MAX, the glibc values, since C leaves them to the implementation."""
    _, exponent = math.frexp(x)
    low = exponent * 0 - 2147483647 - 1
    high = exponent * 0 + 2147483647
    return math.where(x == 0.0, low, math.where(math.isfinite(x), exponent - 1, high))
