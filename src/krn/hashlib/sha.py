from ..frontend.bits import bitselect, majority, rotl, rotr
from ..frontend.kernel import kernel
from ..frontend.memory import Vector
from ..types import i64, u8, u32, u64, uint
from .merkle import Message, merkle_damgard

SHA1_K = (0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xCA62C1D6)
SHA1_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0)
SHA_BITS = (160, 224, 256, 384, 512)
SHA256_K = (
    0x428A2F98,
    0x71374491,
    0xB5C0FBCF,
    0xE9B5DBA5,
    0x3956C25B,
    0x59F111F1,
    0x923F82A4,
    0xAB1C5ED5,
    0xD807AA98,
    0x12835B01,
    0x243185BE,
    0x550C7DC3,
    0x72BE5D74,
    0x80DEB1FE,
    0x9BDC06A7,
    0xC19BF174,
    0xE49B69C1,
    0xEFBE4786,
    0x0FC19DC6,
    0x240CA1CC,
    0x2DE92C6F,
    0x4A7484AA,
    0x5CB0A9DC,
    0x76F988DA,
    0x983E5152,
    0xA831C66D,
    0xB00327C8,
    0xBF597FC7,
    0xC6E00BF3,
    0xD5A79147,
    0x06CA6351,
    0x14292967,
    0x27B70A85,
    0x2E1B2138,
    0x4D2C6DFC,
    0x53380D13,
    0x650A7354,
    0x766A0ABB,
    0x81C2C92E,
    0x92722C85,
    0xA2BFE8A1,
    0xA81A664B,
    0xC24B8B70,
    0xC76C51A3,
    0xD192E819,
    0xD6990624,
    0xF40E3585,
    0x106AA070,
    0x19A4C116,
    0x1E376C08,
    0x2748774C,
    0x34B0BCB5,
    0x391C0CB3,
    0x4ED8AA4A,
    0x5B9CCA4F,
    0x682E6FF3,
    0x748F82EE,
    0x78A5636F,
    0x84C87814,
    0x8CC70208,
    0x90BEFFFA,
    0xA4506CEB,
    0xBEF9A3F7,
    0xC67178F2,
)
SHA512_K = (
    0x428A2F98D728AE22,
    0x7137449123EF65CD,
    0xB5C0FBCFEC4D3B2F,
    0xE9B5DBA58189DBBC,
    0x3956C25BF348B538,
    0x59F111F1B605D019,
    0x923F82A4AF194F9B,
    0xAB1C5ED5DA6D8118,
    0xD807AA98A3030242,
    0x12835B0145706FBE,
    0x243185BE4EE4B28C,
    0x550C7DC3D5FFB4E2,
    0x72BE5D74F27B896F,
    0x80DEB1FE3B1696B1,
    0x9BDC06A725C71235,
    0xC19BF174CF692694,
    0xE49B69C19EF14AD2,
    0xEFBE4786384F25E3,
    0x0FC19DC68B8CD5B5,
    0x240CA1CC77AC9C65,
    0x2DE92C6F592B0275,
    0x4A7484AA6EA6E483,
    0x5CB0A9DCBD41FBD4,
    0x76F988DA831153B5,
    0x983E5152EE66DFAB,
    0xA831C66D2DB43210,
    0xB00327C898FB213F,
    0xBF597FC7BEEF0EE4,
    0xC6E00BF33DA88FC2,
    0xD5A79147930AA725,
    0x06CA6351E003826F,
    0x142929670A0E6E70,
    0x27B70A8546D22FFC,
    0x2E1B21385C26C926,
    0x4D2C6DFC5AC42AED,
    0x53380D139D95B3DF,
    0x650A73548BAF63DE,
    0x766A0ABB3C77B2A8,
    0x81C2C92E47EDAEE6,
    0x92722C851482353B,
    0xA2BFE8A14CF10364,
    0xA81A664BBC423001,
    0xC24B8B70D0F89791,
    0xC76C51A30654BE30,
    0xD192E819D6EF5218,
    0xD69906245565A910,
    0xF40E35855771202A,
    0x106AA07032BBD1B8,
    0x19A4C116B8D2D0C8,
    0x1E376C085141AB53,
    0x2748774CDF8EEB99,
    0x34B0BCB5E19B48A8,
    0x391C0CB3C5C95A63,
    0x4ED8AA4AE3418ACB,
    0x5B9CCA4F7763E373,
    0x682E6FF3D6B2B8A3,
    0x748F82EE5DEFB2FC,
    0x78A5636F43172F60,
    0x84C87814A1F0AB72,
    0x8CC702081A6439EC,
    0x90BEFFFA23631E28,
    0xA4506CEBDE82BDE9,
    0xBEF9A3F7B2C67915,
    0xC67178F2E372532B,
    0xCA273ECEEA26619C,
    0xD186B8C721C0C207,
    0xEADA7DD6CDE0EB1E,
    0xF57D4F7FEE6ED178,
    0x06F067AA72176FBA,
    0x0A637DC5A2C898A6,
    0x113F9804BEF90DAE,
    0x1B710B35131C471B,
    0x28DB77F523047D84,
    0x32CAAB7B40C72493,
    0x3C9EBE0A15C9BEBC,
    0x431D67C49C100D4C,
    0x4CC5D4BECB3E42B6,
    0x597F299CFC657E2A,
    0x5FCB6FAB3AD6FAEC,
    0x6C44198C4A475817,
)
SHA2_IV = (
    0xC1059ED8,
    0x367CD507,
    0x3070DD17,
    0xF70E5939,
    0xFFC00B31,
    0x68581511,
    0x64F98FA7,
    0xBEFA4FA4,
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
    0xCBBB9D5DC1059ED8,
    0x629A292A367CD507,
    0x9159015A3070DD17,
    0x152FECD8F70E5939,
    0x67332667FFC00B31,
    0x8EB44A8768581511,
    0xDB0C2E0D64F98FA7,
    0x47B5481DBEFA4FA4,
    0x6A09E667F3BCC908,
    0xBB67AE8584CAA73B,
    0x3C6EF372FE94F82B,
    0xA54FF53A5F1D36F1,
    0x510E527FADE682D1,
    0x9B05688C2B3E6C1F,
    0x1F83D9ABFB41BD6B,
    0x5BE0CD19137E2179,
)
SHA256_TURNS = (2, 13, 22, 6, 11, 25, 7, 18, 3, 17, 19, 10)
SHA512_TURNS = (28, 34, 39, 14, 18, 41, 1, 8, 7, 19, 61, 6)


@kernel
def sha1_block(words: list[u32], state: list[u32]) -> list[u32]:
    """SHA-1's compression of one block of sixteen words into the state: four stages of twenty rounds."""
    a, b, c, d, e = state
    words = [*words]
    for stage, k in enumerate(SHA1_K):
        for _ in range(20):
            mixed = (bitselect(b, c, d), b ^ c ^ d, majority(b, c, d), b ^ c ^ d)[stage]
            a, b, c, d, e = rotl(a, 5) + mixed + e + k + words[0], a, rotl(b, 30), c, d
            words = [*words[1:], rotl(words[13] ^ words[8] ^ words[2] ^ words[0], 1)]
    return [state[0] + a, state[1] + b, state[2] + c, state[3] + d, state[4] + e]


@kernel
def sha2_block[U: uint](words: list[U], state: list[U]) -> list[U]:
    """SHA-2's compression of a block of sixteen words into the state, by the rounds of its word width.

    SHA-512's rounds take 64-bit words and SHA-256's 32-bit ones."""
    first, *_ = state
    if first.dtype.bits == 64:
        return _rounds(words, state, SHA512_K, SHA512_TURNS)
    return _rounds(words, state, SHA256_K, SHA256_TURNS)


@kernel
def _rounds[U: uint](
    words: list[U],
    state: list[U],
    constants: tuple[int, ...],
    turns: tuple[int, ...],
) -> list[U]:
    big0, big1, small0, small1 = turns[0:3], turns[3:6], turns[6:9], turns[9:12]
    a, b, c, d, e, f, g, h = state
    for k in constants:
        first = h + _sigma(e, big1) + bitselect(e, f, g) + k + words[0]
        second = _sigma(a, big0) + majority(a, b, c)
        a, b, c, d, e, f, g, h = first + second, a, b, c, d + first, e, f, g
        words = [*words[1:], _spread(words[14], small1) + words[9] + _spread(words[1], small0) + words[0]]
    return [word + new for word, new in zip(state, [a, b, c, d, e, f, g, h], strict=False)]


@kernel
def _sigma[U: uint](x: U, turns: tuple[int, ...]) -> U:
    """The XOR of `x` rotated right by each of three amounts."""
    return rotr(x, turns[0]) ^ rotr(x, turns[1]) ^ rotr(x, turns[2])


@kernel
def _spread[U: uint](x: U, turns: tuple[int, ...]) -> U:
    """The XOR of `x` rotated right by two amounts and shifted right by the third."""
    return rotr(x, turns[0]) ^ rotr(x, turns[1]) ^ (x >> turns[2])


@kernel
def sha(data: Vector[u8], start: i64, stop: i64, bits: i64) -> list[u32] | list[u64]:
    """The SHA digest of `bits` bits of data[start:stop], as words whose big-endian bytes are the digest.

    160 is SHA-1; 224 and 256 are SHA-2 on 32-bit words and 384 and 512 on 64-bit words, each from its own starting
    state, a shorter digest the first words of the state."""
    if bits not in SHA_BITS:
        raise ValueError("sha digests have 160, 224, 256, 384 or 512 bits")
    message = Message(data, start, stop)
    if bits == 160:
        return merkle_damgard(message, [u32(v) for v in SHA1_IV], sha1_block, big=True)
    start_state = SHA2_IV[8 * (bits // 128 - 1) : 8 * (bits // 128)]
    if bits > 256:
        return merkle_damgard(message, [u64(v) for v in start_state], sha2_block, big=True)[: bits // 64]
    return merkle_damgard(message, [u32(v) for v in start_state], sha2_block, big=True)[: bits // 32]
