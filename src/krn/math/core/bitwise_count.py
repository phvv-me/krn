from ... import math
from ..._internals.operation import operation
from ...types.numbers.integer import Integer, u32


@operation
def bitwise_count[S: Integer](x: S) -> u32:
    """The number of 1 bits of |x|, as NumPy's bitwise_count: a negative value counts as its magnitude does (-15
    has 4), where `popc` counts the bits of the two's complement pattern, as CUDA's __popc does (5 in 8 bits)."""
    return math.popc(math.abs(x))
