from ..._internals.forms import Binary
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@Binary
@operation
def fmax[F: fp](x: F, y: F) -> F:
    """The larger of x and y, where a NaN operand gives way to the other one (IEEE maxNum, as NVIDIA's fmaxf): NaN only
    when both are NaN. Signed zeros compare as NumPy's fmax does, so fmax(-0.0, 0.0) is -0.0."""
    return y if x != x else x if y != y else x if x >= y else y
