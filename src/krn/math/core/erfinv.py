"""The inverse error functions and the scaled complementary error function of scipy.special, as plain krn code over the
strict primitives of `krn.math`. erfinv and erfcinv start from Giles's single-precision approximation of the inverse
error function, whose tail variable is -log of the product of the operand's two complements, and take four Newton
steps: on erf where erf resolves the step, and on log erfc of the exact complement in the tail. erfcx is exp(x**2)
erfc(x) below 2 and the Laplace continued fraction above. erfinv takes `method=`: on an Apple GPU its approximate
version is Giles's estimate alone, as CUDA's erfinvf and Mojo write it."""

from ... import math
from ..._internals.forms import RealVersioned
from ..._internals.operation import operation
from ...facts.targets import Apple
from ...types.numbers.floating import f32, fp
from ._erf_step import _erf_step
from ._erfc_step import _erfc_step
from ._giles import _giles


@RealVersioned
@operation
def erfinv[F: fp](y: F) -> F:
    """The inverse error function: the x with erf(x) = y, for y in [-1, 1].

    y = 1 gives infinity, y = -1 minus infinity, and any other argument NaN. The precise version is Giles's estimate
    refined by four Newton steps: on erf up to |y| = 1/2,
    and above it on the exact complement 1 - |y|, since erf cannot resolve a step near 1. Measured against scipy float64
    on y in [-0.999, 0.999] and on the tails down to 1e-6 from the edge: max relative error 1.5e-7 in float32 on
    apple_m4 and 1e-7 on neon, and 6e-16 in float64 on neon (the test bound is 1e-6)."""
    magnitude = math.abs(y)
    central = _giles(-math.log((1.0 - y) * (1.0 + y)), y)
    outer = math.abs(central)
    for _ in range(4):
        central = _erf_step(central, y)
        outer = _erfc_step(outer, 1.0 - magnitude)
    value = math.where(magnitude <= 0.5, central, math.where(y < 0.0, -outer, outer))
    return math.where(magnitude < 1.0, value, math.where(magnitude == 1.0, y * math.inf, math.nan))


# every f32 in (-1, 1) with a normal result, on the M4 Pro, 2026-11-27 (worst: 3.756 at 0.2718, 2.252 at 5.3e-38)
erfinv.within(f32, approx={Apple: 3.76}, precise={Apple: 2.26})


@erfinv.on(Apple, method="approx")
def _(y: f32):
    """The approximate erfinv of an f32 on an Apple GPU: Giles's estimate alone, with no Newton step.

    One logarithm and two polynomials; y = 1 and y = -1 give the infinities, and past them the logarithm of a negative
    product is NaN."""
    estimate = _giles(-math.log((1.0 - y) * (1.0 + y)), y)
    edge = y * math.inf
    return edge if math.abs(y) == 1.0 else estimate
