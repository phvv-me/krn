from ..._internals.forms import Modulus
from ._base import fp, operation


@Modulus
@operation
def imag[F: fp](x: F) -> F:
    """The imaginary part of x, a float of the type of the parts: a real operand has a zero one."""
    return x.dtype(0.0)
