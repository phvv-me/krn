from ..._internals.forms import Analytic
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Analytic
@operation
def deg2rad[F: fp](x: F) -> F:
    """Radians of x degrees: x times pi over 180, rounded once in x's type."""
    return x * 0.017453292519943295
