from ..._internals.forms import Modulus
from ._base import fp, operation


@Modulus
@operation
def real[F: fp](x: F) -> F:
    """The real part of x, a float of the type of the parts: a real operand is its own real part."""
    return x
