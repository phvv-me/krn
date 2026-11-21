from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ...types.numbers.integer import i32, u64
from ..half_directed import _parts


@kernel
def _half_centered[H: fp](x: H) -> tuple[i32, u64]:
    """A finite x above zero as a whole power of two and a significand in [sqrt(1/2), sqrt(2)).

    The significand is a count of 2**-62. Centring it on one keeps the logarithm of a value beside one small on
    both sides, so nothing cancels when the power of two is added to it."""
    unit = int(1.0 / x.dtype.eps)
    span = 16384 // unit - 1 + (10 if unit == 1024 else 7)  # the bias and the digits: the exponent of a unit
    size, field = _parts(x)
    wide = math.max(size.to(u64), size.to(u64) * 0 + 1)
    lead = 63 - math.clz(wide).to(i32)
    raised = wide << (62 - lead).to(u64)
    above = raised >= 6521908912666391106  # sqrt(2) as a count of 2**-62
    power = lead + field - span + math.where(above, lead * 0 + 1, lead * 0)
    return power, math.where(above, raised >> 1, raised)
