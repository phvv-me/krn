from ._base import Unary, fp, operation
from ._half_turn_remainder import _half_turn_remainder
from ._pi_trig import _pi_trig


@Unary
@operation
def cotdg[F: fp](x: F) -> F:
    """The cotangent of x degrees: plus infinity at the multiples of 180 degrees, zero at odd multiples of 90 degrees;
    NaN and infinity give NaN."""
    _, _, _, cotangent = _pi_trig(_half_turn_remainder(x))
    return cotangent
