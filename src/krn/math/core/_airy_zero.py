from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from .airy import airy


@operation
def _airy_guess[F: fp](k: F, kind: F) -> F:
    """McMahon's start for the k-th zero of Ai (kind 0), Ai' (kind 1), Bi (kind 2) or Bi' (kind 3). With
    t = 3 pi (4k - s) / 8, where s = 1 for the zeros of Ai and Bi' and s = 3 for those of Ai' and Bi, the zero is
    -t**(2/3) (1 + c1 / t**2 + c2 / t**4), with (c1, c2) = (5/48, -5/36) for the functions and (-7/48, 35/288) for
    their derivatives."""
    derivative = math.floor(kind * 0.5) * 2.0 != kind
    shift = math.where((kind == 1.0) or (kind == 2.0), k * 0.0 + 3.0, k * 0.0 + 1.0)
    t = 3.141592653589793 * 0.375 * (4.0 * k - shift)
    c1 = math.where(derivative, k * 0.0 - 7.0 / 48.0, k * 0.0 + 5.0 / 48.0)
    c2 = math.where(derivative, k * 0.0 + 35.0 / 288.0, k * 0.0 - 5.0 / 36.0)
    return -math.exp((2.0 / 3.0) * math.log(t)) * (1.0 + c1 / (t * t) + c2 / (t * t * t * t))


@operation
def _airy_zero[F: fp](k: F, kind: F) -> F:
    """The k-th zero of Ai (kind 0), Ai' (kind 1), Bi (kind 2) or Bi' (kind 3): McMahon's start, then twelve Newton
    steps. The value is Ai, Ai', Bi or Bi' and the slope is Ai', x Ai, Bi' or x Bi, since the derivatives of Ai' and Bi'
    are x Ai and x Bi."""
    x = _airy_guess(k, kind)
    for _ in range(12):
        ai, aip, bi, bip = airy(x)
        value = math.where(kind < 0.5, ai, math.where(kind < 1.5, aip, math.where(kind < 2.5, bi, bip)))
        slope = math.where(kind < 0.5, aip, math.where(kind < 1.5, x * ai, math.where(kind < 2.5, bip, x * bi)))
        x = x - value / slope
    return x
