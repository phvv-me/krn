from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._half_turn_remainder import _half_turn_remainder
from ._half_turn_sign import _half_turn_sign
from ._pi_trig import _pi_trig


@Unary
@operation
def cosdg[F: fp](x: F) -> F:
    """The cosine of x degrees: exact 1, 0 and -1 at multiples of 90 degrees; NaN and infinity give NaN. Measured on
    apple_m4 in float32 against scipy float64 over x in [-720, 720]: relative error 1.2e-7; the test bound is relative
    1e-6 with an absolute floor of 1e-6."""
    _, cosine, _, _ = _pi_trig(_half_turn_remainder(x))
    return _half_turn_sign(x) * cosine
