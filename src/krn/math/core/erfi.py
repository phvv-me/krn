from ._base import fp, math, operation
from .dawsn import dawsn


@operation
def erfi[F: fp](x: F) -> F:
    """The imaginary error function erfi(x) = -i erf(i x) = 2 exp(x**2) dawsn(x) / sqrt(pi): odd, zero at zero, and
    infinite once exp(x**2) overflows, which is for |x| above about 9.4 in float32 and about 26.6 in float64."""
    return 1.1283791670955126 * math.exp(x * x) * dawsn(x)
