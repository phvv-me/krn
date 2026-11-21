from ..._internals.operation import operation
from ...types.numbers.integer import u32


@operation
def umul24(x: u32, y: u32) -> u32:
    """The low 32 bits of the product of the low 24 bits of x and of y, as CUDA's __umul24."""
    return (x & 0xFFFFFF) * (y & 0xFFFFFF)
