from ..._internals.operation import operation
from ...types.numbers.integer import u16


@operation
def bswap16(x: u16) -> u16:
    """The two bytes of x in the other order."""
    return (x << 8) | (x >> 8)
