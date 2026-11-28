from ._base import Unary, fp, operation
from ._half_turn_remainder import _half_turn_remainder
from ._half_turn_sign import _half_turn_sign
from ._pi_trig import _pi_trig


@Unary
@operation
def cosdg[F: fp](x: F) -> F:
    """The cosine of x degrees: exact 1, 0 and -1 at multiples of 90 degrees; NaN and infinity give NaN."""
    _, cosine, _, _ = _pi_trig(_half_turn_remainder(x))
    return _half_turn_sign(x) * cosine
