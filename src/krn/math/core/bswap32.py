from ..._internals.operation import operation
from ...types.numbers.integer import u32


@operation
def bswap32(x: u32) -> u32:
    """The four bytes of x in the other order."""
    return (x << 24) | ((x & 0xFF00) << 8) | ((x >> 8) & 0xFF00) | (x >> 24)
