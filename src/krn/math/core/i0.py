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
def i0[F: fp](x: F) -> F:
    """The modified Bessel function of order 0 (scipy i0): even, one at zero, infinite from about 91.

    NaN at infinity. e**|x| is split at 88, so float32 does not overflow before I0 does.

    Approximate, measured on apple_m4 over the float32 study sample: 2.1 ulp (neon 2.1).
    """
    ax = math.abs(x)
    series = _i0_series(ax)
    head = math.where(ax <= 88.0, ax, 88.0)
    above = math.exp(head) * (math.exp(ax - head) * _i0e_above_8(ax))
    value = math.where(ax <= 8.0, series, above)
    return math.where(ax == math.inf, math.nan, value)


@i0.on(Apple, method="approx")
def _(x: f32):
    """The approximate I0 of an f32 on an Apple GPU: a power series below 8, i0e's far series past it.

    Past BESSEL_I_EDGE it is e**|x| times I0_FAR_TERMS(16 / |x| - 1) / sqrt(|x|), the exponential taken as two
    halves, h (h s), so it does not overflow before I0 does, near 91."""
    size = math.abs(x)
    near = math.polyval(size * size, I0_NEAR_TERMS)
    held = math.fmax(size, BESSEL_I_EDGE)
    half = math.exp(0.5 * size, method="precise")
    far = half * (half * (math.chebval(16.0 / held - 1.0, I0_FAR_TERMS) / math.sqrt(held)))
    return near if size <= BESSEL_I_EDGE else (far if size == size else size)
