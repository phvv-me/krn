from ..._internals.forms import Modulus
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Modulus
@operation
def real[F: fp](x: F) -> F:
    """The real part of x, a float of the type of the parts: a real operand is its own real part."""
    return x
