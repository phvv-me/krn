from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ...types.numbers.integer import i64


@operation
def llround[F: fp](x: F) -> i64:
    """x rounded to the nearest integer, ties away from zero, as an i64: C's llround. The value is exact while |x| is
    below 2**63; beyond that range C leaves the result unspecified."""
    whole = math.trunc(x)
    frac = x - whole
    sign = x * 0.0 - 1.0 if x < 0.0 else x * 0.0 + 1.0
    return (whole + (sign if math.abs(frac) >= 0.5 else x * 0.0)).to(i64)
