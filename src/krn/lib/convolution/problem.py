from ..._internals.dataclass import value
from ...types.numbers.floating import FloatingPoint


@value
class Problem:
    """One convolution as a vendor library reads it: the element type, the shapes of the input, the weight and the
    output, the window on each spatial axis, the groups, and whether it is the transpose (a backward data pass)."""

    dtype: type[FloatingPoint]
    x: tuple[int, ...]
    w: tuple[int, ...]
    out: tuple[int, ...]
    stride: tuple[int, ...]
    padding: tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int
    transposed: bool
