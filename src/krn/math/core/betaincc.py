from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp
from ._beta_edge import _beta_edge
from ._beta_lower import _beta_lower


@operation
def betaincc[F: fp](a: F, b: F, x: F) -> F:
    """The complementary regularized incomplete beta function 1 - I_x(a, b), in [0, 1], with the same domain and
    zero-shape edges as betainc. Below the mean it is one minus the direct value, and above it the mirror I_(1-x)(b, a)
    itself, so the upper tail keeps its relative accuracy. Measured against the study's reference (scipy float64): at
    most 32 units in float32 on apple_m4 and 19 on neon, and at most 21 units in float64 on neon; the worst are tails
    near e**-16 to e**-19, where the rounding of the exponent sets the floor."""
    near = x < a / (a + b)
    lower = 1.0 - _beta_lower(a, b, math.where(near, x, 0.25))
    upper = _beta_lower(b, a, math.where(near, 0.25, 1.0 - x))
    value = math.where(near, lower, upper)
    value = math.where((a == 0.0) or (b == 0.0), 1.0 - _beta_edge(a, x), value)
    return math.where(
        (a >= 0.0) and (b >= 0.0) and ((a > 0.0) or (b > 0.0)) and (x >= 0.0) and (x <= 1.0), value, math.nan
    )
