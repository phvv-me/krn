from collections.abc import Callable
from typing import overload

from .frontend.bits import bitselect, majority, rotl, rotr
from .frontend.kernel import kernel
from .frontend.memory import Vector
from .frontend.records import struct
from .types import Integer, i64, u8, u32, u64, uint
from .types.numbers.integer import Idx

__all__ = ["IEEE", "crc", "md5", "murmur3", "sha", "xxh", "xxh_bytes"]

IEEE = 0xEDB88320

MD5_K = (
    (0xD76AA478, 0xE8C7B756, 0x242070DB, 0xC1BDCEEE, 0xF57C0FAF, 0x4787C62A, 0xA8304613, 0xFD469501),
    (0x698098D8, 0x8B44F7AF, 0xFFFF5BB1, 0x895CD7BE, 0x6B901122, 0xFD987193, 0xA679438E, 0x49B40821),
    (0xF61E2562, 0xC040B340, 0x265E5A51, 0xE9B6C7AA, 0xD62F105D, 0x02441453, 0xD8A1E681, 0xE7D3FBC8),
    (0x21E1CDE6, 0xC33707D6, 0xF4D50D87, 0x455A14ED, 0xA9E3E905, 0xFCEFA3F8, 0x676F02D9, 0x8D2A4C8A),
    (0xFFFA3942, 0x8771F681, 0x6D9D6122, 0xFDE5380C, 0xA4BEEA44, 0x4BDECFA9, 0xF6BB4B60, 0xBEBFBC70),
    (0x289B7EC6, 0xEAA127FA, 0xD4EF3085, 0x04881D05, 0xD9D4D039, 0xE6DB99E5, 0x1FA27CF8, 0xC4AC5665),
    (0xF4292244, 0x432AFF97, 0xAB9423A7, 0xFC93A039, 0x655B59C3, 0x8F0CCC92, 0xFFEFF47D, 0x85845DD1),
    (0x6FA87E4F, 0xFE2CE6E0, 0xA3014314, 0x4E0811A1, 0xF7537E82, 0xBD3AF235, 0x2AD7D2BB, 0xEB86D391),
)
MD5_SHIFTS = (7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21)
MD5_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)
SHA256_K = (
    (0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5),
    (0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174),
    (0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA),
    (0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967),
    (0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85),
    (0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070),
    (0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3),
    (0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2),
)
SHA2_IV = (
    (0xC1059ED8, 0x367CD507, 0x3070DD17, 0xF70E5939, 0xFFC00B31, 0x68581511, 0x64F98FA7, 0xBEFA4FA4),
    (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19),
)

PRIME32_2 = 0x85EBCA77
PRIME32_3 = 0xC2B2AE3D
PRIME32_4 = 0x27D4EB2F
PRIME32_5 = 0x165667B1
PRIME64_1 = 0x9E3779B185EBCA87
PRIME64_2 = 0xC2B2AE3D27D4EB4F
PRIME64_3 = 0x165667B19E3779F9
PRIME64_4 = 0x85EBCA77C2B2AE63
PRIME64_5 = 0x27D4EB2F165667C5


@struct
class Message:
    """The bytes data[start:stop] of a buffer, which MD5 and SHA-2 read padded."""

    data: Vector[u8]
    start: i64
    stop: i64


@kernel
def crc[U: uint, I: Integer](data: Vector[u8], start: I, stop: I, polynomial: U) -> U:
    """The reflected CRC of data[start:stop] by `polynomial`, in a register of its type: `u32(IEEE)` is zlib's CRC-32.

    The register starts and ends inverted, and takes one bit at a time: no table, no allocation."""
    state = ~polynomial.dtype(0)
    cursor = start
    while cursor < stop:
        state = state ^ data[cursor]
        for _ in range(8):
            state = (state >> 1) ^ (polynomial & (0 - (state & 1)))
        cursor += 1
    return ~state


@kernel
def murmur3(x: u32, seed: u32) -> u32:
    """MurmurHash3 x86_32 of one four-byte key."""
    scrambled = rotl(x * 0xCC9E2D51, 15) * 0x1B873593
    return _mix((rotl(seed ^ scrambled, 13) * 5 + 0xE6546B64) ^ 4, (16, 13, 16), (0x85EBCA6B, 0xC2B2AE35))


@overload
def xxh(x: u32, seed: Idx) -> u32: ...
@overload
def xxh(x: u64, seed: Idx) -> u64: ...
@kernel
def xxh[U: (u32, u64), I: Integer](x: U, seed: I | int) -> u32 | u64:
    """XXH32 of a four-byte key `x` and XXH64 of an eight-byte one, the seed taken in the key's type."""
    state = x.dtype(seed)
    if x.dtype.bits == 64:
        return _avalanche64(_word64(state + PRIME64_5 + 8, x))
    state = rotl(state + PRIME32_5 + 4 + x * PRIME32_3, 17) * PRIME32_4
    return _mix(state, (15, 13, 16), (PRIME32_2, PRIME32_3))


@kernel
def xxh_bytes[I: Integer](data: Vector[u8], start: I, stop: I, seed: u64) -> u64:
    """XXH64 of data[start:stop], without alignment requirements or allocation."""
    state = seed + PRIME64_5
    if stop - start >= 32:
        state = _lanes64(data, start, stop, seed)
    cursor = start + (stop - start) // 32 * 32
    state = state + u64(stop - start)
    for _ in range((stop - cursor) // 8):
        state = _word64(state, _load(data, cursor, u64))
        cursor += 8
    if stop - cursor >= 4:
        state = rotl(state ^ (_load(data, cursor, u32) * PRIME64_1), 23) * PRIME64_2 + PRIME64_3
        cursor += 4
    while cursor < stop:
        state = rotl(state ^ (data[cursor] * PRIME64_5), 11) * PRIME64_1
        cursor += 1
    return _avalanche64(state)


@kernel
def md5(data: Vector[u8], start: i64, stop: i64) -> list[u32]:
    """The MD5 of data[start:stop] as four words, whose little-endian bytes in order are the digest."""
    return _merkle_damgard(Message(data, start, stop), [u32(v) for v in MD5_IV], _md5_block, big=False)


@kernel
def sha(data: Vector[u8], start: i64, stop: i64, bits: i64) -> list[u32]:
    """The SHA-2 digest of 224 or 256 `bits` of data[start:stop], as words whose big-endian bytes are the digest."""
    if bits not in (224, 256):
        raise ValueError("sha digests have 224 or 256 bits")
    state = [u32(v) for v in SHA2_IV[bits // 256]]
    return _merkle_damgard(Message(data, start, stop), state, _sha256_block, big=True)[: bits // 32]


@kernel
def _mix[U: uint](x: U, shifts: tuple[int, ...], multipliers: tuple[int, int]) -> U:
    """The xorshift-multiply finalizer of `x`: each multiplier follows `x ^= x >> shift`, and the last shift closes."""
    for shift, multiplier in zip(shifts, multipliers, strict=False):
        x = (x ^ (x >> shift)) * multiplier
    return x ^ (x >> shifts[-1])


@kernel
def _avalanche64[U: uint](state: U) -> U:
    return _mix(state, (33, 29, 32), (PRIME64_2, PRIME64_3))


@kernel
def _round64[U: uint](acc: U | int, lane: U) -> U:
    return rotl(acc + lane * PRIME64_2, 31) * PRIME64_1


@kernel
def _word64[U: uint](state: U, word: U) -> U:
    return rotl(state ^ _round64(0, word), 27) * PRIME64_1 + PRIME64_4


@kernel
def _lanes64[I: Integer](data: Vector[u8], start: I, stop: I, seed: u64) -> u64:
    """The four lanes over the whole 32-byte stripes of data[start:stop], converged into one state."""
    lane1, lane2, lane3, lane4 = seed + PRIME64_1 + PRIME64_2, seed + PRIME64_2, seed, seed - PRIME64_1
    cursor = start
    for _ in range((stop - start) // 32):
        lane1 = _round64(lane1, _load(data, cursor, u64))
        lane2 = _round64(lane2, _load(data, cursor + 8, u64))
        lane3 = _round64(lane3, _load(data, cursor + 16, u64))
        lane4 = _round64(lane4, _load(data, cursor + 24, u64))
        cursor += 32
    state = rotl(lane1, 1) + rotl(lane2, 7) + rotl(lane3, 12) + rotl(lane4, 18)
    for lane in (lane1, lane2, lane3, lane4):
        state = (state ^ _round64(0, lane)) * PRIME64_1 + PRIME64_4
    return state


@kernel
def _md5_block(words: list[u32], state: list[u32]) -> list[u32]:
    """MD5's compression of one block of sixteen words into the state."""
    a, b, c, d = state
    for i in range(64):
        mixed = (bitselect(b, c, d), bitselect(d, b, c), b ^ c ^ d, c ^ (b | ~d))[i // 16]
        read = (i, 5 * i + 1, 3 * i + 5, 7 * i)[i // 16] % 16
        a, b, c, d = d, b + rotl(a + mixed + MD5_K[i // 8][i % 8] + words[read], MD5_SHIFTS[i // 16 * 4 + i % 4]), b, c
    return [state[0] + a, state[1] + b, state[2] + c, state[3] + d]


@kernel
def _sha256_block(words: list[u32], state: list[u32]) -> list[u32]:
    """SHA-256's compression of one block of sixteen words into the state."""
    a, b, c, d, e, f, g, h = state
    for k in [k for row in SHA256_K for k in row]:
        first = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + bitselect(e, f, g) + k + words[0]
        second = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + majority(a, b, c)
        a, b, c, d, e, f, g, h = first + second, a, b, c, d + first, e, f, g
        words = [*words[1:], _spread(words[14], (17, 19, 10)) + words[9] + _spread(words[1], (7, 18, 3)) + words[0]]
    return [word + new for word, new in zip(state, [a, b, c, d, e, f, g, h], strict=False)]


@kernel
def _spread(x: u32, turns: tuple[int, int, int]) -> u32:
    """The XOR of `x` rotated right by two amounts and shifted right by the third."""
    return rotr(x, turns[0]) ^ rotr(x, turns[1]) ^ (x >> turns[2])


@kernel
def _append_byte[W: uint, I: Integer](word: W, byte: u8, k: I | int, *, big: bool) -> W:
    """Append byte `k`, in stream order, to a word: big-endian for SHA-2, little-endian for the others."""
    wide = word.dtype(byte)
    return (word << 8) | wide if big else word | (wide << (8 * k))


@kernel
def _load[U: uint, I: Integer](data: Vector[u8], at: I | int, kind: type[U], *, big=False) -> U:
    """The word of type `kind` that starts at byte `at`, with no alignment requirement."""
    word = kind(0)
    for k in range(kind.bits // 8):
        word = _append_byte(word, data[at + k], k, big=big)
    return word


@kernel
def _padded_byte(message: Message, at: i64 | int, total: i64 | int, *, big: bool) -> u8:
    """Byte `at` of the message padded to `total` bytes: the message, 0x80, zeros, and its length in bits as the last
    eight bytes."""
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
def _padded_word(message: Message, at: i64 | int, total: i64 | int, *, big: bool) -> u32:
    word = u32(0)
    for k in range(4):
        word = _append_byte(word, _padded_byte(message, at + k, total, big=big), k, big=big)
    return word


@kernel
def _merkle_damgard(
    message: Message, state: list[u32], compress: Callable[[list[u32], list[u32]], list[u32]], *, big: bool
) -> list[u32]:
    """The state after folding the padded message into `state`, one block of sixteen words at a time, by
    `compress(words, state)`. Whole blocks of the message are read without the test for its padding."""
    count = message.stop - message.start
    whole, total = count // 64 * 64, (count + 72) // 64 * 64
    state = [*state]
    for at in range(message.start, message.start + whole, 64):
        state = compress([_load(message.data, at + 4 * k, u32, big=big) for k in range(16)], state)
    for at in range(whole, total, 64):
        state = compress([_padded_word(message, at + 4 * k, total, big=big) for k in range(16)], state)
    return state
