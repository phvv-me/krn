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
    unit = math.copysign(1.0, magnitude)  # 1.0 in x's type: a literal alone has no dtype in a kernel
    tiny = magnitude < 7.888609052210118e-31  # 2**-100
    a = math.where(tiny, magnitude * 1.2676506002282294e30, magnitude)  # 2**100 scales a subnormal exactly
    good = a > 0.0 and a < math.inf
    held = math.where(good, a, unit)
    estimate = math.floor(math.log2(held)) + unit
    probe = math.ldexp(held, -estimate.to(i32))
    correction = math.where(probe >= 1.0, unit, math.where(probe < 0.5, -unit, unit - unit))
    exponent = math.where(good, estimate + correction, unit - unit)
    m = math.ldexp(held, -exponent.to(i32))
    bias = math.where(tiny, unit * 100.0, unit - unit)
    return math.where(good, math.copysign(m, x), x), math.where(good, exponent - bias, unit - unit).to(i32)
