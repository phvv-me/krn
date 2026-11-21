from ... import math
from ..._internals.forms import Unary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Unary
@operation
def ndtri_exp[F: fp](y: F) -> F:
    """The inverse of log_ndtr: ndtri(exp(y)) for y <= 0, and minus infinity at minus infinity. Below minus eight exp
    underflows, so four Newton steps on log_ndtr from -sqrt(-2y) are used there, with the slope phi / Phi equal to
    1.2533 erfcx(-x / sqrt 2). Above log(1/2) the complement -expm1(y) carries the digits, and ndtri is odd about one
    half. Measured on apple_m4 in float32 against scipy float64: max relative error 2.1e-5 over y in [-20, -1e-6] (the
    test asserts 5e-5 relative, with an absolute floor of 1e-6)."""
    x = -math.sqrt(-2.0 * y)
    for _ in range(4):
        x = x - (math.log_ndtr(x) - y) * 1.2533141373155001 * math.erfcx(-x * 0.7071067811865476)
    lower = math.where((y < -8.0) and (y > -math.inf), x, math.ndtri(math.exp(y)))
    return math.where(y < -0.6931471805599453, lower, -math.ndtri(-math.expm1(y)))
