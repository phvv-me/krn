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
def i1[F: fp](x: F) -> F:
    """The modified Bessel function of order 1 (scipy i1): odd, zero at zero, infinite from about 91.

    NaN at infinity. e**|x| is split at 88, so float32 does not overflow before I1 does.

    Approximate, measured on apple_m4 over the float32 study sample: 2.6 ulp (neon 2.6).
    """
    ax = math.abs(x)
    series = _i1_series(ax)
    head = math.where(ax <= 88.0, ax, 88.0)
    above = math.exp(head) * (math.exp(ax - head) * _i1e_above_8(ax))
    value = math.where(ax == math.inf, math.nan, math.where(ax <= 8.0, series, above))
    return math.where(x < 0.0, -value, value)


@i1.on(Apple, method="approx")
def _(x: f32):
    """The approximate I1 of an f32 on an Apple GPU: a power series below 8, i1e's far series past it.

    Past BESSEL_I_EDGE it is e**|x| times I1_FAR_TERMS(16 / |x| - 1) / sqrt(|x|), the exponential taken as two
    halves, h (h s), so it does not overflow before I1 does, near 91; odd in x."""
    size = math.abs(x)
    near = size * math.polyval(size * size, I1_NEAR_TERMS)
    held = math.fmax(size, BESSEL_I_EDGE)
    half = math.exp(0.5 * size, method="precise")
    far = half * (half * (math.chebval(16.0 / held - 1.0, I1_FAR_TERMS) / math.sqrt(held)))
    value = near if size <= BESSEL_I_EDGE else (far if size == size else size)
    return -value if x < 0.0 else value
