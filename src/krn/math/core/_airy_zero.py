from ._base import fp, math, operation
from .airy import airy


@operation
def _airy_guess[F: fp](k: F, kind: F) -> F:
    """McMahon's start for the k-th zero of Ai (kind 0), Ai' (kind 1), Bi (kind 2) or Bi' (kind 3)."""
    derivative = math.floor(kind * 0.5) * 2.0 != kind
    shift = k * 0.0 + 3.0 if (kind == 1.0) or (kind == 2.0) else k * 0.0 + 1.0
    t = 3.141592653589793 * 0.375 * (4.0 * k - shift)
    c1 = k * 0.0 - 7.0 / 48.0 if derivative else k * 0.0 + 5.0 / 48.0
    c2 = k * 0.0 + 35.0 / 288.0 if derivative else k * 0.0 - 5.0 / 36.0
    return -math.exp((2.0 / 3.0) * math.log(t)) * (1.0 + c1 / (t * t) + c2 / (t * t * t * t))


@operation
def _airy_zero[F: fp](k: F, kind: F) -> F:
    """The k-th zero of Ai (kind 0), Ai' (kind 1), Bi (kind 2) or Bi' (kind 3): McMahon's start, then twelve Newton
    steps."""
    x = _airy_guess(k, kind)
    for _ in range(12):
        ai, aip, bi, bip = airy(x)
        value = ai if kind < 0.5 else aip if kind < 1.5 else bi if kind < 2.5 else bip
        slope = aip if kind < 0.5 else x * ai if kind < 1.5 else bip if kind < 2.5 else x * bi
        x = x - value / slope
    return x
