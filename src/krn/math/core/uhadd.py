from ..._internals.operation import operation
from ...types.numbers.integer import u32


@operation
def uhadd(x: u32, y: u32) -> u32:
    """The unsigned average of x and y rounded down, without overflow, as CUDA's __uhadd."""
    return (x & y) + ((x ^ y) >> 1)
