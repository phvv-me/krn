from ... import math
from ..._internals.forms import Modulus
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Modulus
@operation
def angle[F: fp](x: F) -> F:
    """The angle of x from the positive real axis, in radians in (-pi, pi].

    A real operand gives 0 where it is positive and pi where it is negative, a zero taking the side of its sign, as
    `atan2(0, x)` does. A complex one gives `atan2(imag, real)`."""
    return math.atan2(x.dtype(0.0), x)
