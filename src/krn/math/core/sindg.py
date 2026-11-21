"""Trigonometry in degrees, cosm1, sinc and radian of scipy.special and torch.special, as plain krn code over the
pi-scaled functions of `krn.math`. An angle is reduced modulo 180 degrees by an exact subtraction, the sign of the
removed half turns is applied to sine and cosine, and the reduced angle is evaluated from its complementary angle when
it exceeds 45 degrees, so a value near zero or near a pole keeps its digits. Multiples of 90 degrees are exact."""

from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._half_turn_remainder import _half_turn_remainder
from ._half_turn_sign import _half_turn_sign
from ._pi_trig import _pi_trig


@Unary
@operation
def sindg[F: fp](x: F) -> F:
    """The sine of x degrees: exact 0, 1 and -1 at the multiples of 90 degrees; NaN and infinity give NaN. Measured on
    apple_m4 in float32 against scipy float64 over x in [-720, 720]: relative error 1.5e-7 (absolute 1.2e-7); the test
    bound is relative 1e-6 with an absolute floor of 1e-6."""
    sine, _, _, _ = _pi_trig(_half_turn_remainder(x))
    return _half_turn_sign(x) * sine
