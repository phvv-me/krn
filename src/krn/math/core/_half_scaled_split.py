from ... import math
from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from ...types.numbers.integer import i32, u16, u64
from ..half_directed import _parts
from ._shifted import _shifted


@kernel
def _half_scaled_split[H: fp](x: H, factor: u64, places: i32) -> tuple[i32, u64]:
    """The whole part of the finite x * factor / 2**places, rounded down, and the rest as a count of 2**-64.

    The product of the significand of x and `factor` is exact in 64 bits. A size of 2**12 or more is held at 2**12,
    past the range of every half, with no rest: the caller only needs to know that it is far."""
    unit = int(1.0 / x.dtype.eps)
    span = 16384 // unit - 1 + (10 if unit == 1024 else 7)  # the bias and the digits: the exponent of a unit
    size, field = _parts(x)
    wide = size.to(u64) * factor
    place = field - span - places + 64  # the product counts 2**(place - 64)
    far = wide != 0 and (place - 1 - math.clz(wide).to(i32)) >= 12
    rest = math.where(far or place > 63, wide * 0, _shifted(wide, place))
    whole = math.where(far, wide * 0 + 4096, _shifted(wide, place - 64)).to(i32)
    down = math.bitcast(x, u16) >= 0x8000
    below = -whole - math.where(rest != 0, whole * 0 + 1, whole * 0)
    return math.where(down, below, whole), math.where(down, rest * 0 - rest, rest)
