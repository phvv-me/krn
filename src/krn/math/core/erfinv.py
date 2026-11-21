"""The inverse error functions and the scaled complementary error function of scipy.special, as plain krn code over the
strict primitives of `krn.math`. erfinv and erfcinv start from Giles's single-precision approximation of the inverse
error function, whose tail variable is -log of the product of the operand's two complements, and take four Newton
steps: on erf where erf resolves the step, and on log erfc of the exact complement in the tail. erfcx is exp(x**2)
erfc(x) below 2 and the Laplace continued fraction above."""

from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._erf_step import _erf_step
from ._erfc_step import _erfc_step
from ._giles import _giles


@operation
def erfinv[F: fp](y: F) -> F:
    """The inverse error function: the x with erf(x) = y, for -1 <= y <= 1; y = 1 gives infinity, y = -1 gives minus
    infinity, and any other argument gives NaN. Giles's estimate refined by four Newton steps: on erf up to |y| = 1/2,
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
