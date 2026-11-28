from ..._internals.forms import Analytic
from ._base import fp, operation


@Analytic
@operation
def rad2deg[F: fp](x: F) -> F:
    """Degrees of x radians: x times 180 over pi, rounded once in x's type."""
    return x * 57.29577951308232
