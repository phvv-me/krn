"""The float functions of the CUDA Math API that `krn.math` lacked: the positive difference, the reciprocal cube root
and reciprocal hypotenuse, the Euclidean length of three and four values with its reciprocals, and the sine and cosine
of pi times an operand as a pair. Each is krn source over the functions of `krn.math` it names, so it lowers on every
target those lower on. The length of a whole array, CUDA's `norm` and `rnorm`, is the tile reduction `x.norm()`."""

from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def fdim[F: fp](x: F, y: F) -> F:
    """The positive difference: x - y where x is above y, and +0 where it is not; a NaN operand gives NaN."""
    return math.where(x > y, x - y, math.where(x <= y, 0.0, x + y))
