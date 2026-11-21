from ..._internals.operation import operation
from ...types.numbers.integer import u32, u64
from .bswap32 import bswap32


@operation
def bswap64(x: u64) -> u64:
    """The eight bytes of x in the other order: the two halves swapped, each with its bytes reversed."""
    low = bswap32((x & 0xFFFFFFFF).to(u32)).to(u64)
    high = bswap32((x >> 32).to(u32)).to(u64)
    return (low << 32) | high
