from ..._internals.forms import Analytic
from ._base import fp, operation


@Analytic
@operation
def deg2rad[F: fp](x: F) -> F:
    """Radians of x degrees: x times pi over 180, rounded once in x's type."""
    return x * 0.017453292519943295
