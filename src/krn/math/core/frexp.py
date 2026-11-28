from ... import math
from ..._internals.forms import Scaled
from ..._internals.operation import operation
from ...types import i32
from ...types.numbers.floating import fp


@Scaled
@operation
def frexp[F: fp](x: F) -> tuple[F, i32]:
    """The mantissa and exponent of x, as (m, e) with x = m * 2**e and 0.5 <= |m| < 1. Zero, infinity and NaN return
    themselves with exponent 0. A subnormal x is scaled by 2**100 first, which is exact, so every finite x is split
    exactly; the exponent comes from log2, corrected by one step where log2 rounds across a power of two. Apple flushes
    float32 subnormal operands, so there a subnormal x returns (x, 0)."""
    magnitude = math.abs(x)
    unit = math.copysign(1.0, magnitude)
    tiny = magnitude < 7.888609052210118e-31
    a = magnitude * 1.2676506002282294e30 if tiny else magnitude
    good = a > 0.0 and a < math.inf
    held = a if good else unit
    estimate = math.floor(math.log2(held)) + unit
    probe = math.ldexp(held, -estimate.to(i32))
    correction = unit if probe >= 1.0 else -unit if probe < 0.5 else unit - unit
    exponent = estimate + correction if good else unit - unit
    m = math.ldexp(held, -exponent.to(i32))
    bias = unit * 100.0 if tiny else unit - unit
    return math.copysign(m, x) if good else x, (exponent - bias if good else unit - unit).to(i32)
