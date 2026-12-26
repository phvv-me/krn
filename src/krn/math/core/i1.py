from ..._internals.forms import RealVersioned
from ._base import CPU, NV, Apple, f32, fp, math, operation
from .constants import BESSEL_I_EDGE, I1_FAR_TERMS, I1_NEAR_TERMS
from .functions import _i1_series, _i1e_above_8


@RealVersioned
@operation
def i1[F: fp](x: F) -> F:
    """The modified Bessel function of order 1 (scipy i1): odd, zero at zero, infinite from about 91."""
    ax = math.abs(x)
    series = _i1_series(ax)
    head = math.where(ax <= 88.0, ax, 88.0)
    above = math.exp(head) * (math.exp(ax - head) * _i1e_above_8(ax))
    value = math.where(ax == math.inf, math.nan, series if ax <= 8.0 else above)
    return -value if x < 0.0 else value


i1.within(f32, approx={NV: 7.4, Apple: 8.4}, precise={NV: 5.8, Apple: 6.2, CPU: 6.2})


@i1.on(Apple | NV, method="approx")
def _(x: f32):
    """The approximate I1 of an f32 on a GPU: a power series below 8, i1e's far series past it."""
    size = math.abs(x)
    near = size * math.poly(size * size, I1_NEAR_TERMS)
    held = math.fmax(size, BESSEL_I_EDGE)
    half = math.exp(0.5 * size, method="precise")
    far = half * (half * (math.cheb(16.0 / held - 1.0, I1_FAR_TERMS) / math.sqrt(held)))
    value = near if size <= BESSEL_I_EDGE else (far if size == size else size)
    return -value if x < 0.0 else value
