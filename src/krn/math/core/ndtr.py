"""The normal distribution functions and the logistic and logit functions of scipy.special, as plain krn code over
erfc, erfcx, erfcinv and softplus. ndtr is 0.5 erfc(-x / sqrt 2); log_ndtr uses erfcx below zero, so its tail stays
finite where ndtr underflows; ndtri is -sqrt 2 erfcinv(2 p), and ndtri_exp composes it with exp."""

from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import operation
from ...facts.targets import Apple
from ...types.numbers.floating import f32, fp
from ._erfc_corrected import _erfc_corrected
from ._erfc_far import _erfc_far
from .constants import ERF_NEAR, ERF_NEAR_TERMS

SQRT_HALF = 0.7071067811865476
SQRT_TWO = 1.4142135623730951


@RealVersioned
@operation
def ndtr[F: fp](x: F) -> F:
    """The standard normal cumulative distribution function Phi(x) = erfc(-x / sqrt 2) / 2; NaN gives NaN.

    Measured on apple_m4 in float32 against scipy float64: max relative error 2e-7 on x in [-9, 9] (the test bound is
    1e-5)."""
    return 0.5 * _erfc_corrected(-x, 4097.0, 1.2101617104478969e-08)


@ndtr.on(Apple, method="approx")
def _(x: f32):
    """The approximate Phi of an f32 on an Apple GPU: erfc's approximate form at t = -x / sqrt 2.

    Near zero, (1 - t ERF_NEAR_TERMS(t**2)) / 2; past it, half of `_erfc_far` of t**2 = x**2 / 2 from the exact square
    of x halved, so the argument is never rounded, and 1 minus that for a positive x."""
    size = math.abs(x)
    scaled = -x * SQRT_HALF
    near = 0.5 - 0.5 * (scaled * math.polyval(scaled * scaled, ERF_NEAR_TERMS))
    held = math.fmax(size, ERF_NEAR * SQRT_TWO)
    z = held * held
    tail = 0.5 * _erfc_far(0.5 * z, 0.5 * math.fma(held, held, -z), SQRT_TWO / held)
    far = 1.0 - tail if x > 0.0 else tail
    return near if size < ERF_NEAR * SQRT_TWO else (far if size == size else size)
