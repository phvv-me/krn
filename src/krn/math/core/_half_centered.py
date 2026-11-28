from ..half_directed import _parts
from ._base import fp, i32, kernel, math, u64


@kernel
def _half_centered[H: fp](x: H) -> tuple[i32, u64]:
    """A finite x above zero as a whole power of two and a significand in [sqrt(1/2), sqrt(2))."""
    unit = int(1.0 / x.dtype.eps)
    span = 16384 // unit - 1 + (10 if unit == 1024 else 7)
    size, field = _parts(x)
    wide = math.max(size.to(u64), size.to(u64) * 0 + 1)
    lead = 63 - math.clz(wide).to(i32)
    raised = wide << (62 - lead).to(u64)
    above = raised >= 6521908912666391106
    power = lead + field - span + (lead * 0 + 1 if above else lead * 0)
    return power, raised >> 1 if above else raised
