from ..frontend.kernel import kernel
from ..frontend.memory import Vector
from ..types import Integer, u8, u64, uint
from .constants import GOLDEN64


@kernel
def append_byte[W: uint, I: Integer](word: W, byte: u8, k: I | int, *, big: bool) -> W:
    """Append byte k in stream order to an unsigned word."""
    wide = word.dtype(byte)
    return (word << 8) | wide if big else word | (wide << (8 * k))


@kernel
def prefix[U: uint, I: Integer, J: Integer](
    data: Vector[u8], at: I | int, kind: type[U], count: J | int, *, big=False
) -> U:
    """The word of type `kind` made of the `count` bytes from byte `at`.

    The higher bytes are zero, and the bytes need no alignment.
    """
    word = kind(0)
    for k in range(count):
        word = append_byte(word, data[at + k], k, big=big)
    return word


@kernel
def load[U: uint, I: Integer](data: Vector[u8], at: I | int, kind: type[U], *, big=False) -> U:
    """The word of type `kind` that starts at byte `at`, with no alignment requirement.

    It is little-endian, or big-endian when `big`, as SHA-1 and SHA-2 read their message words."""
    return prefix(data, at, kind, kind.bits // 8, big=big)


@kernel
def mix[U: uint](x: U, shifts: tuple[int, ...], multipliers: tuple[int, int]) -> U:
    """The xorshift-multiply finalizer of `x`.

    Each multiplier follows `x ^= x >> shift`, and the last shift closes: MurmurHash3's fmix, xxHash's avalanche and
    splitmix64 are this function with their own constants.
    """
    for shift, multiplier in zip(shifts, multipliers, strict=False):
        x = (x ^ (x >> shift)) * multiplier
    return x ^ (x >> shifts[-1])


@kernel
def splitmix64(x: u64) -> u64:
    """The splitmix64 step, including its increment; a bijection over 64-bit keys."""
    return mix(x + GOLDEN64, (30, 27, 31), (0xBF58476D1CE4E5B9, 0x94D049BB133111EB))


@kernel
def combine(h: u64 | int, field_hash: u64) -> u64:
    """Chain field hashes in order. This is not an external standard and has no oracle."""
    mixed = field_hash + GOLDEN64 + (h << 6)
    return splitmix64(h ^ (mixed + (h >> 2)))
