from ..._internals.forms import RealVersioned
from ._base import CPU, NV, Apple, f32, fp, math, operation
from .constants import BESSEL_I_EDGE, I1_FAR_TERMS, I1_NEAR_TERMS
from .functions import _i1_series, _i1e_above_8


@RealVersioned
@operation
def i1e[F: fp](x: F) -> F:
    """e**-|x| I1(x), the scaled Bessel function (scipy i1e): odd, zero at zero and at infinity."""
    ax = math.abs(x)
    small = math.exp(-ax) * _i1_series(ax)
    large = _i1e_above_8(ax)
    value = math.where(ax == math.inf, 0.0, small if ax <= 8.0 else large)
    return -value if x < 0.0 else value


i1e.within(f32, approx={NV: 5.8, Apple: 7.7}, precise={NV: 5.8, Apple: 6.4, CPU: 5.6})


@i1e.on(Apple, method="approx")
def _(x: f32):
    """The approximate e**-|x| I1(x) of an f32 on an Apple GPU: two series fitted here, split at 8."""
    size = math.abs(x)
    near = math.exp(-size) * (size * math.poly(size * size, I1_NEAR_TERMS))
    held = math.fmax(size, BESSEL_I_EDGE)
    far = math.cheb(16.0 / held - 1.0, I1_FAR_TERMS) / math.sqrt(held)
    value = near if size <= BESSEL_I_EDGE else (far if size == size else size)
    return -value if x < 0.0 else value
