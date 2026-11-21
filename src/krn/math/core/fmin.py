from ... import math
from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def fmin[F: fp](x: F, y: F) -> F:
    """The smaller of x and y, where a NaN operand gives way to the other one (IEEE minNum, as NVIDIA's fminf): NaN only
    when both are NaN. Signed zeros compare as NumPy's fmin does, so fmin(-0.0, 0.0) is -0.0."""
    return math.where(x != x, y, math.where(y != y, x, math.where(x <= y, x, y)))
