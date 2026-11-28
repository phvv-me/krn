from ._base import fp, math, operation
from ._beta_edge import _beta_edge
from ._beta_lower import _beta_lower


@operation
def betaincc[F: fp](a: F, b: F, x: F) -> F:
    """The complementary regularized incomplete beta function 1 - I_x(a, b), in [0, 1], with the same domain and
    zero-shape edges as betainc."""
    near = x < a / (a + b)
    lower = 1.0 - _beta_lower(a, b, math.where(near, x, 0.25))
    upper = _beta_lower(b, a, math.where(near, 0.25, 1.0 - x))
    value = lower if near else upper
    value = 1.0 - _beta_edge(a, x) if (a == 0.0) or (b == 0.0) else value
    return math.where(
        (a >= 0.0) and (b >= 0.0) and ((a > 0.0) or (b > 0.0)) and (x >= 0.0) and (x <= 1.0), value, math.nan
    )
