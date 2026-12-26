from collections.abc import Callable

from ..frontend.kernel import kernel
from ..frontend.memory import Vector
from ..frontend.records import struct
from ..types import i64, u8, u64, uint
from .parts import append_byte, load


@struct
class Message:
    """The bytes data[start:stop] of a buffer, which a hash reads padded."""

    data: Vector[u8]
    start: i64
    stop: i64


@kernel
def padded_byte(message: Message, at: i64 | int, total: i64 | int, *, big: bool) -> u8:
    """Byte `at` of the message padded to `total` bytes.

    The message, 0x80, zeros, and the bit length in the last eight bytes, big-endian when `big` (SHA) and little-endian
    otherwise (MD5)."""
    count = message.stop - message.start
    shift = 8 * (at - (total - 8))
    if big:
        shift = 56 - shift
    byte = u8(0)
    if at < count:
        byte = message.data[message.start + at]
    elif at == count:
        byte = u8(0x80)
    elif at >= total - 8:
        byte = u8((u64(count) * 8 >> shift) & 0xFF)
    return byte


@kernel
def padded_word[U: uint](message: Message, at: i64 | int, total: i64 | int, kind: type[U], *, big: bool) -> U:
    """The word of type `kind` at byte `at` of the padded message, in the hash's byte order."""
    word = kind(0)
    for k in range(kind.bits // 8):
        word = append_byte(word, padded_byte(message, at + k, total, big=big), k, big=big)
    return word


@kernel
def block_words[U: uint](data: Vector[u8], at: i64 | int, kind: type[U], *, big: bool) -> list[U]:
    """The sixteen words of a block that lies wholly inside the message."""
    width = kind.bits // 8
    return [load(data, at + width * k, kind, big=big) for k in range(16)]


@kernel
def merkle_damgard[U: uint](
    message: Message, state: list[U], compress: Callable[[list[U], list[U]], list[U]], *, big: bool
) -> list[U]:
    """The state after folding the padded message into `state`, one block of sixteen words at a time.

    `compress(words, state)` folds one block. The words have the type of the state's, and the length field is two of
    them: eight bytes for MD5, SHA-1 and SHA-256, sixteen for SHA-384 and SHA-512."""
    first, *_ = state
    kind = first.dtype
    width, size = kind.bits // 8, 2 * kind.bits
    whole = (message.stop - message.start) // size * size
    total = (message.stop - message.start + 2 * width + size) // size * size
    state = [*state]
    for at in range(message.start, message.start + whole, size):
        state = compress(block_words(message.data, at, kind, big=big), state)
    for at in range(whole, total, size):
        state = compress([padded_word(message, at + width * k, total, kind, big=big) for k in range(16)], state)
    return state
