from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._beta_edge import _beta_edge
from ._beta_lower import _beta_lower


@operation
def betainc[F: fp](a: F, b: F, x: F) -> F:
    """The regularized incomplete beta function I_x(a, b), in [0, 1], for a, b >= 0 not both zero and 0 <= x <= 1; any
    other argument gives NaN. With a = 0 it is zero at x = 0 and one above, and with b = 0 it is zero below x = 1 and
    one at x = 1 (scipy's edges). Below the mean a / (a + b) it is computed directly, and above it as one minus the
    mirror I_(1-x)(b, a), so the small side is never the complement of a larger value. Measured against the study's
    reference (scipy float64): at most 16 units in float32 on apple_m4 and neon, and at most 20 units in float64 on
    neon; the worst are far tails, near e**-27 in float32, where the rounding of the exponent sets the floor."""
    near = x < a / (a + b)
    lower = _beta_lower(a, b, math.where(near, x, 0.25))
    upper = _beta_lower(b, a, math.where(near, 0.25, 1.0 - x))
    value = math.where(near, lower, 1.0 - upper)
    value = math.where((a == 0.0) or (b == 0.0), _beta_edge(a, x), value)
    return math.where(
        (a >= 0.0) and (b >= 0.0) and ((a > 0.0) or (b > 0.0)) and (x >= 0.0) and (x <= 1.0), value, math.nan
    )
