from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._gamma_fraction import _gamma_fraction
from ._gamma_series import _gamma_series


@Binary
@operation
def gammainc[F: fp](a: F, x: F) -> F:
    """The regularized lower incomplete gamma function P(a, x) = gamma(a, x) / gamma(a), in [0, 1]: a power series below
    x = a + 1 and one minus a continued fraction above it. A non-positive a gives NaN, except that a = 0 gives 1 for
    x > 0. Measured against scipy on the table's sample: 30 units in float32 on apple_m4 and neon, and 28 in float64 on
    neon. The worst inputs have P near 1e-8 at a near 7, where the exponent a log(x / a) is about 17 and its rounding
    sets the error."""
    near = x < a + 1.0
    lower = _gamma_series(a, math.where(near, x, a + 1.0))
    upper = 1.0 - _gamma_fraction(a, math.where(near, a + 2.0, x))
    value = math.where(near, lower, upper)
    value = math.where(x == 0.0, 0.0, value)
    value = math.where(x == math.inf, 1.0, value)
    return math.where(a > 0.0, value, math.where(a == 0.0, math.where(x > 0.0, a * 0.0 + 1.0, math.nan), math.nan))
