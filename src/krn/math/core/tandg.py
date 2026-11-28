from ._base import Unary, fp, math, operation
from ._half_turn_remainder import _half_turn_remainder
from ._pi_trig import _pi_trig


@Unary
@operation
def tandg[F: fp](x: F) -> F:
    """The tangent of x degrees, with the poles at odd multiples of 90 degrees given as plus infinity, as scipy's tandg
    gives them; NaN and infinity give NaN."""
    r = _half_turn_remainder(x)
    _, _, tangent, _ = _pi_trig(r)
    return math.where(math.abs(r) == 90.0, math.inf, tangent)
