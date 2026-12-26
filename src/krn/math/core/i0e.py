from ..._internals.forms import RealVersioned
from ._base import CPU, NV, Apple, f32, fp, math, operation
from .constants import BESSEL_I_EDGE, I0_FAR_TERMS, I0_NEAR_TERMS
from .functions import _i0_series, _i0e_above_8


@RealVersioned
@operation
def i0e[F: fp](x: F) -> F:
    """e**-|x| I0(x), the scaled Bessel function (scipy i0e): even, one at zero, zero at infinity."""
    ax = math.abs(x)
    small = math.exp(-ax) * _i0_series(ax)
    large = _i0e_above_8(ax)
    value = small if ax <= 8.0 else large
    return math.where(ax == math.inf, 0.0, value)


i0e.within(f32, approx={NV: 7.9, Apple: 8.8}, precise={NV: 6.6, Apple: 7, CPU: 7.1})


@i0e.on(Apple | NV, method="approx")
def _(x: f32):
    """The approximate e**-|x| I0(x) of an f32 on a GPU: two series fitted here, split at 8."""
    size = math.abs(x)
    near = math.exp(-size) * math.poly(size * size, I0_NEAR_TERMS)
    held = math.fmax(size, BESSEL_I_EDGE)
    far = math.cheb(16.0 / held - 1.0, I0_FAR_TERMS) / math.sqrt(held)
    return near if size <= BESSEL_I_EDGE else (far if size == size else size)
