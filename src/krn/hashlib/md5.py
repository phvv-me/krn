from ..frontend.bits import bitselect, rotl
from ..frontend.kernel import kernel
from ..frontend.memory import Vector
from ..types import u8, u32
from .merkle import Message, merkle_damgard

MD5_K = (
    0xD76AA478,
    0xE8C7B756,
    0x242070DB,
    0xC1BDCEEE,
    0xF57C0FAF,
    0x4787C62A,
    0xA8304613,
    0xFD469501,
    0x698098D8,
    0x8B44F7AF,
    0xFFFF5BB1,
    0x895CD7BE,
    0x6B901122,
    0xFD987193,
    0xA679438E,
    0x49B40821,
    0xF61E2562,
    0xC040B340,
    0x265E5A51,
    0xE9B6C7AA,
    0xD62F105D,
    0x02441453,
    0xD8A1E681,
    0xE7D3FBC8,
    0x21E1CDE6,
    0xC33707D6,
    0xF4D50D87,
    0x455A14ED,
    0xA9E3E905,
    0xFCEFA3F8,
    0x676F02D9,
    0x8D2A4C8A,
    0xFFFA3942,
    0x8771F681,
    0x6D9D6122,
    0xFDE5380C,
    0xA4BEEA44,
    0x4BDECFA9,
    0xF6BB4B60,
    0xBEBFBC70,
    0x289B7EC6,
    0xEAA127FA,
    0xD4EF3085,
    0x04881D05,
    0xD9D4D039,
    0xE6DB99E5,
    0x1FA27CF8,
    0xC4AC5665,
    0xF4292244,
    0x432AFF97,
    0xAB9423A7,
    0xFC93A039,
    0x655B59C3,
    0x8F0CCC92,
    0xFFEFF47D,
    0x85845DD1,
    0x6FA87E4F,
    0xFE2CE6E0,
    0xA3014314,
    0x4E0811A1,
    0xF7537E82,
    0xBD3AF235,
    0x2AD7D2BB,
    0xEB86D391,
)
MD5_SHIFTS = (7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21)  # four a round, each round's own four
MD5_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)


@kernel
def md5_block(words, state):
    """MD5's compression of one block of sixteen words into the state."""
    a, b, c, d = state
    for i, k in enumerate(MD5_K):
        mixed = (bitselect(b, c, d), bitselect(d, b, c), b ^ c ^ d, c ^ (b | ~d))[i // 16]
        read = (i, 5 * i + 1, 3 * i + 5, 7 * i)[i // 16] % 16  # the word each round reads
        a, b, c, d = d, b + rotl(a + mixed + k + words[read], MD5_SHIFTS[i // 16 * 4 + i % 4]), b, c
    return [state[0] + a, state[1] + b, state[2] + c, state[3] + d]


@kernel
def md5(data: Vector[u8], start, stop):
    """The MD5 of data[start:stop] as four words, whose little-endian bytes in order are the digest."""
    return merkle_damgard(Message(data, start, stop), [u32(v) for v in MD5_IV], md5_block, big=False)
