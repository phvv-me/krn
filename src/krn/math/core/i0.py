from ..._internals.forms import RealVersioned
from ._base import CPU, NV, Apple, f32, fp, math, operation
from .constants import BESSEL_I_EDGE, I0_FAR_TERMS, I0_NEAR_TERMS
from .functions import _i0_series, _i0e_above_8


@RealVersioned
@operation
def i0[F: fp](x: F) -> F:
    """The modified Bessel function of order 0 (scipy i0): even, one at zero, infinite from about 91."""
    ax = math.abs(x)
    series = _i0_series(ax)
    head = math.where(ax <= 88.0, ax, 88.0)
    above = math.exp(head) * (math.exp(ax - head) * _i0e_above_8(ax))
    value = series if ax <= 8.0 else above
    return math.where(ax == math.inf, math.nan, value)


i0.within(f32, approx={NV: 6.6, Apple: 7.4}, precise={NV: 5.3, Apple: 5.8, CPU: 5.4})


@i0.on(Apple | NV, method="approx")
def _(x: f32):
    """The approximate I0 of an f32 on a GPU: a power series below 8, i0e's far series past it."""
    size = math.abs(x)
    near = math.poly(size * size, I0_NEAR_TERMS)
    held = math.fmax(size, BESSEL_I_EDGE)
    half = math.exp(0.5 * size, method="precise")
    far = half * (half * (math.cheb(16.0 / held - 1.0, I0_FAR_TERMS) / math.sqrt(held)))
    return near if size <= BESSEL_I_EDGE else (far if size == size else size)
