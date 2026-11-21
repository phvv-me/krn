from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .dawsn import dawsn


@operation
def erfi[F: fp](x: F) -> F:
    """The imaginary error function erfi(x) = -i erf(i x) = 2 exp(x**2) dawsn(x) / sqrt(pi): odd, zero at zero, and
    infinite once exp(x**2) overflows, which is for |x| above about 9.4 in float32 and about 26.6 in float64. Measured
    against mpmath over x in [-8, 8]: relative error 2.1e-6 in float32 on apple_m4, where exp(x**2) takes the rounded
    square; float64 has its own row, erfi_wide, with relative error 7.4e-16 on neon. The test bound is relative 5e-6,
    with no absolute floor."""
    return 1.1283791670955126 * math.exp(x * x) * dawsn(x)
