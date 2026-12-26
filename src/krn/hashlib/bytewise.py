from ..frontend.kernel import kernel
from ..frontend.memory import Vector
from ..types import u8, u32, u64, uint
from ..types.numbers.integer import Integer


@kernel
def fnv1a[U: (u32, u64)](x: U) -> U:
    """FNV-1a over the little-endian bytes of `x`, by the offset basis and prime of its width.

    32-bit and 64-bit keys take their own basis and prime."""
    wide = x.dtype.bits == 64
    state = type(x)(0xCBF29CE484222325 if wide else 0x811C9DC5)
    prime = 0x100000001B3 if wide else 0x01000193
    for k in range(x.dtype.bits // 8):
        state = (state ^ ((x >> (8 * k)) & 255)) * prime
    return state


@kernel
def crc[U: uint, I: Integer](data: Vector[u8], start: I, stop: I, polynomial: U) -> U:
    """The reflected CRC of data[start:stop] by `polynomial`, in a register of its type.

    `u32(IEEE)` is zlib's CRC-32, `u32(CASTAGNOLI)` CRC-32C and `u64(XZ)` CRC-64/XZ. The register starts and ends
    inverted, and takes one bit at a time: no table, no allocation.
    """
    state = ~polynomial.dtype(0)
    cursor = start
    while cursor < stop:
        state = state ^ data[cursor]
        for _ in range(8):
            state = (state >> 1) ^ (polynomial & (0 - (state & 1)))
        cursor += 1
    return ~state
