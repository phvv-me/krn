from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def pseudo_huber[F: fp](delta: F, r: F) -> F:
    """The pseudo-Huber loss, delta**2 * (sqrt(1 + (r / delta)**2) - 1), computed without overflow or cancellation: as
    |r| squared over 1 + sqrt(1 + (r / delta)**2) inside |r| < delta, and as delta * |r| over sqrt(1 + (delta / r)**2)
    + delta / |r| beyond. Zero for a zero delta or r, infinity for a negative delta, and NaN for an infinite delta
    (scipy pseudo_huber).

    Precise, measured on apple_m4 over a dense grid of float32 pairs: 3 ulp.
    """
    t = math.abs(r) / delta
    s = delta / math.abs(r)
    near = math.abs(r) * (math.abs(r) / (1.0 + math.sqrt(1.0 + t * t)))
    far = math.abs(r) * (delta / (math.sqrt(1.0 + s * s) + s))
    finite = math.where(math.abs(r) < delta, near, far)
    return math.where(
        delta < 0.0,
        math.inf,
        math.where(delta == 0.0 or r == 0.0, 0.0, math.where(math.isfinite(delta), finite, math.nan)),
    )
