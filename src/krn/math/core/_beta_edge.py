from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _beta_edge[F: fp](a: F, x: F) -> F:
    """I_x(a, b) when one shape is zero and the other positive: with a = 0 it is zero at x = 0 and one above it, and
    with b = 0 it is zero below x = 1 and one at x = 1, the values scipy gives at those edges."""
    return math.where(a == 0.0, math.where(x > 0.0, 1.0, 0.0), math.where(x < 1.0, 0.0, 1.0))
