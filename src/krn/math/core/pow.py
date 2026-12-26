from ..._internals.forms import Power
from ._base import (
    AMD,
    CPU,
    F16,
    NV,
    Apple,
    Tensor,
    Tile,
    _libm,
    f32,
    fp,
    intercepted_by_capture,
    math,
    native,
    operation,
)
from .exp2 import exp2
from .log2 import log2


@Power
@_libm
@native(Apple, air={(F16, F16): "libm.pow"})
@operation
def pow[F: fp](
    x: F | Tile[F] | Tensor[F],
    y: F | float | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """Power x to the y through libm; a zero base to a negative power gives infinity, minus infinity for minus zero to
    an odd integer, and a negative base to a non-integer power gives NaN."""
    intercepted_by_capture("math.pow")


pow.within(f32, approx={NV: 210, Apple: 340}, precise={NV: 2, Apple: 8, CPU: 0.78})


@pow.on(NV | Apple | AMD, method="approx")
def _(x: f32, y: f32):
    """The approximate power on a GPU, 2**(y log2 |x|), with the precise one's signs and special values."""
    size = math.abs(x)
    value = f32(1.0) if y == 0.0 or size == 1.0 else exp2(y * log2(size, method="precise"))
    whole = math.trunc(y) == y
    odd = whole and math.trunc(y * 0.5) * 2.0 != y
    signed = (-value if odd else value) if whole or size == 0.0 or size == math.inf else math.nan
    return signed if math.signbit(x) else value
