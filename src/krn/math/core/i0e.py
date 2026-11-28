"""Modified Bessel functions of the first kind of orders 0 and 1 (i0, i0e, i1, i1e) of scipy.special, composed in plain
krn code: positive power series on [0, 8], Cephes' Chebyshev fits of the scaled functions above 8, and the unscaled
value rebuilt by e**|x|. Each keeps scipy's special cases."""

from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import operation
from ...facts.targets import Apple
from ...types.numbers.floating import f32, fp
from ._i0_series import _i0_series
from ._i0e_above_8 import _i0e_above_8
from .constants import BESSEL_I_EDGE, I0_FAR_TERMS, I0_NEAR_TERMS


@RealVersioned
@operation
def i0e[F: fp](x: F) -> F:
    """e**-|x| I0(x), the scaled Bessel function (scipy i0e): even, one at zero, zero at infinity.

    Approximate, measured on apple_m4 over the float32 study sample: 4.0 ulp (neon 2.5).
    """
    ax = math.abs(x)
    small = math.exp(-ax) * _i0_series(ax)
    large = _i0e_above_8(ax)
    value = math.where(ax <= 8.0, small, large)
    return math.where(ax == math.inf, 0.0, value)


@i0e.on(Apple, method="approx")
def _(x: f32):
    """The approximate e**-|x| I0(x) of an f32 on an Apple GPU: two series fitted here, split at 8.

    Within 4e-7 of the value in a float32 simulation; even in x."""
    size = math.abs(x)
    near = math.exp(-size) * math.polyval(size * size, I0_NEAR_TERMS)
    held = math.fmax(size, BESSEL_I_EDGE)
    far = math.chebval(16.0 / held - 1.0, I0_FAR_TERMS) / math.sqrt(held)
    return near if size <= BESSEL_I_EDGE else (far if size == size else size)
