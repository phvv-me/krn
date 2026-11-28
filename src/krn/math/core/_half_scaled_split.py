from ..half_directed import _parts
from ._base import fp, i32, kernel, math, u16, u64
from ._shifted import _shifted


@kernel
def _half_scaled_split[H: fp](x: H, factor: u64, places: i32) -> tuple[i32, u64]:
    """The whole part of the finite x * factor / 2**places, rounded down, and the rest as a count of 2**-64."""
    unit = int(1.0 / x.dtype.eps)
    span = 16384 // unit - 1 + (10 if unit == 1024 else 7)
    size, field = _parts(x)
    wide = size.to(u64) * factor
    place = field - span - places + 64
    far = wide != 0 and (place - 1 - math.clz(wide).to(i32)) >= 12
    rest = wide * 0 if far or place > 63 else _shifted(wide, place)
    whole = (wide * 0 + 4096 if far else _shifted(wide, place - 64)).to(i32)
    down = math.bitcast(x, u16) >= 0x8000
    below = -whole - (whole * 0 + 1 if rest != 0 else whole * 0)
    return below if down else whole, rest * 0 - rest if down else rest
