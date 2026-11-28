from ._base import fp, math, operation
from ._beta_edge import _beta_edge
from ._beta_lower import _beta_lower


@operation
def betainc[F: fp](a: F, b: F, x: F) -> F:
    """The regularized incomplete beta function I_x(a, b), in [0, 1], for a, b >= 0 not both zero and 0 <= x <= 1; any
    other argument gives NaN."""
    near = x < a / (a + b)
    lower = _beta_lower(a, b, math.where(near, x, 0.25))
    upper = _beta_lower(b, a, math.where(near, 0.25, 1.0 - x))
    value = lower if near else 1.0 - upper
    value = _beta_edge(a, x) if (a == 0.0) or (b == 0.0) else value
    return math.where(
        (a >= 0.0) and (b >= 0.0) and ((a > 0.0) or (b > 0.0)) and (x >= 0.0) and (x <= 1.0), value, math.nan
    )
