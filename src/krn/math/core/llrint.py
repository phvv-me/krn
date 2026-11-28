from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ...types.numbers.integer import i64


@operation
def llrint[F: fp](x: F) -> i64:
    """x rounded to the nearest integer, ties to even, as an i64: C's llrint. The value is exact while |x| is below
    2**63; beyond that range C leaves the result unspecified."""
    whole = math.trunc(x)
    frac = x - whole
    sign = x * 0.0 - 1.0 if x < 0.0 else x * 0.0 + 1.0
    odd = whole - 2.0 * math.floor(whole * 0.5) != 0.0
    step = sign if math.abs(frac) > 0.5 else x * 0.0 if math.abs(frac) < 0.5 else sign if odd else x * 0.0
    return (whole + step).to(i64)
