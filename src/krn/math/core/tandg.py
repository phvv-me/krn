from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._half_turn_remainder import _half_turn_remainder
from ._pi_trig import _pi_trig


@Unary
@operation
def tandg[F: fp](x: F) -> F:
    """The tangent of x degrees, with the poles at odd multiples of 90 degrees given as plus infinity, as scipy's
    tandg gives them; NaN and infinity give NaN. Measured on apple_m4 in float32 against scipy float64 over x in
    [-720, 720]: relative error 2.3e-7, the poles exact; the test bound is relative 1e-6 with an absolute floor of
    1e-6."""
    r = _half_turn_remainder(x)
    _, _, tangent, _ = _pi_trig(r)
    return math.where(math.abs(r) == 90.0, math.inf, tangent)
