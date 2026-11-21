from ... import math
from ...types.numbers.floating import fp
from .dawsn import dawsn


def erfi_wide[F: fp](x: F) -> F:
    """erfi for float64, the float64 row of erfi: exp(x**2) is corrected for the rounding of x * x by the exact residual
    of Dekker's split of x at 2**27 + 1."""
    square = x * x
    t = 134217729.0 * x
    high = t - (t - x)
    low = x - high
    residual = ((high * high - square) + 2.0 * high * low) + low * low
    return 1.1283791670955126 * math.exp(square) * (1.0 + residual) * dawsn(x)
