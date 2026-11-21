from ..._internals.operation import operation
from ...types.numbers.integer import i32


@operation
def mul24(x: i32, y: i32) -> i32:
    """The low 32 bits of the product of the signed low 24 bits of x and of y, as CUDA's __mul24."""
    return ((x << 8) >> 8) * ((y << 8) >> 8)
