from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import operation
from ...facts.targets import Apple
from ...types.numbers.floating import f32, fp
from ._i1_series import _i1_series
from ._i1e_above_8 import _i1e_above_8
from .constants import BESSEL_I_EDGE, I1_FAR_TERMS, I1_NEAR_TERMS


@RealVersioned
@operation
def i1e[F: fp](x: F) -> F:
    """e**-|x| I1(x), the scaled Bessel function (scipy i1e): odd, zero at zero and at infinity.

    Approximate, measured on apple_m4 over the float32 study sample: 3.3 ulp (neon 2.6).
    """
    ax = math.abs(x)
    small = math.exp(-ax) * _i1_series(ax)
    large = _i1e_above_8(ax)
    value = math.where(ax == math.inf, 0.0, math.where(ax <= 8.0, small, large))
    return math.where(x < 0.0, -value, value)


@i1e.on(Apple, method="approx")
def _(x: f32):
    """The approximate e**-|x| I1(x) of an f32 on an Apple GPU: two series fitted here, split at 8.

    Within 4e-7 of the value in a float32 simulation; odd in x."""
    size = math.abs(x)
    near = math.exp(-size) * (size * math.polyval(size * size, I1_NEAR_TERMS))
    held = math.fmax(size, BESSEL_I_EDGE)
    far = math.chebval(16.0 / held - 1.0, I1_FAR_TERMS) / math.sqrt(held)
    value = near if size <= BESSEL_I_EDGE else (far if size == size else size)
    return -value if x < 0.0 else value
