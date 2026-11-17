"""The hashes of `krn.hashlib` against published vectors and pure-Python references, on every device `krn.devices()`
lists.

The references are written from the published algorithms and must reproduce the published vectors before any device
is compared, so a wrong reference fails here and never reads as a wrong device. Sources, all upstream (none is a file
of this repository):
- the xxHash sanity table, XXH32 and XXH64 for lengths 0 to 33 at seeds 0 and PRIME32: tests/sanity_test_vectors.h at
  commit 464645e7627a83d39351d206ba76889bf1942770 of github.com/Cyan4973/xxHash (the commit that last changed the file),
  whose sanity buffer the sanity generator rebuilds, matching all 8322 of its entries;
- MurmurHash3_x86_32 vectors: Appleby's test strings, as quoted at stackoverflow.com/questions/14747343;
- SMHasher's verification value 0xB0F57EE3: src/main.cpp at commit 92cf3702fcfaadc84eb7bef59825a23e0cd84f56 of
  github.com/aappleby/smhasher (the commit that last changed the file);
- the splitmix64 outputs for seed 1234567: rosettacode.org, Pseudo-random numbers/Splitmix64, which follows Vigna's
  splitmix64.c at prng.di.unimi.it/splitmix64.c.

murmur3_32 and xxh32 take one 32-bit key, so they are checked on the four little-endian bytes of that key, and a byte
array is refused by name. xxh64_bytes takes any byte range: it is swept over lengths 0 to 33 at start offsets 0 to 3,
which covers the 1, 2, 3, 4 and 8-byte tails and one 32-byte stripe. A hash has no tolerance: the bound is zero.
"""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError
from krn.hashlib import murmur3_32, murmur3_32_bytes, splitmix64, xxh32, xxh32_bytes, xxh64, xxh64_bytes

M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
PRIME32 = 0x9E3779B1
PRIME64_1, PRIME64_2, PRIME64_3, PRIME64_4, PRIME64_5 = (
    0x9E3779B185EBCA87,
    0xC2B2AE3D27D4EB4F,
    0x165667B19E3779F9,
    0x85EBCA77C2B2AE63,
    0x27D4EB2F165667C5,
)
PRIME32_1, PRIME32_2, PRIME32_3, PRIME32_4, PRIME32_5 = (
    0x9E3779B1,
    0x85EBCA77,
    0xC2B2AE3D,
    0x27D4EB2F,
    0x165667B1,
)
MURMUR_C1, MURMUR_C2 = 0xCC9E2D51, 0x1B873593
SANITY_MULTIPLIER = 11400714785074694797  # the sanity generator's step; it reproduces every entry of the table below

# length: (XXH32 seed 0, XXH32 seed PRIME32, XXH64 seed 0, XXH64 seed PRIME32), from the xxHash sanity table
SANITY = {
    0: (0x02CC5D05, 0x36B78AE7, 0xEF46DB3751D8E999, 0xAC75FDA2929B17EF),
    1: (0xCF65B03E, 0xB4545AA4, 0xE934A84ADB052768, 0x5014607643A9B4C3),
    2: (0x1151BEE4, 0x1EDB879A, 0x5D48CD60A77E23FF, 0x9E93152232D54A39),
    3: (0xC23884F5, 0x1A269947, 0xFF7E1959CB50794A, 0xAA8584E83660F7D1),
    4: (0xA9DE7CE9, 0x2BAAFE83, 0x9136A0DCA57457EE, 0xCAAB286BD8E9FDB5),
    5: (0xEB1734BB, 0x5874DAB0, 0x9B046FB1397F09A5, 0x2AF5249930F984EC),
    6: (0x659F0C97, 0x0BCF25C5, 0xC72565B7154268A8, 0xCA4C6723580E8EF6),
    7: (0x5E1056CD, 0x3ED9D3FC, 0x6C83909A9F01ED25, 0xF98D03B1AD6F9293),
    8: (0xA3F6F44B, 0xC2A8E239, 0xCDBCF538E71D1348, 0xFE0C047A5353CDAC),
    9: (0xFFB82A24, 0xD35632C6, 0x554B1AE991EDA6B6, 0x7908265248F6D73F),
    10: (0xB1E5032E, 0x18679D60, 0x5D00E7351392EA84, 0x2A8AE16B86CD2F12),
    11: (0x0CF2F032, 0xE0E99838, 0x6345D5746F35DA70, 0xEAA08A8C8BE3CCCF),
    12: (0xE89B5F9B, 0x05A6C4B5, 0x0723BF50086EAD9A, 0x8252819F4E506951),
    13: (0xC537DE02, 0x1298ADD0, 0xC2E5013E3C40BCF7, 0x4DF437A291CB1039),
    14: (0x1208E7E2, 0x6AF1D1FE, 0x8282DCC4994E35C8, 0xC3BD6BF63DEB6DF0),
    15: (0x6B859E14, 0xAD53090D, 0x180719316D622D84, 0xD61105C20E91F99F),
    16: (0x93BA3759, 0xA94FC1E1, 0x98C90B57FDFCB55C, 0xC900AD2D536B607E),
    17: (0x89FDC23E, 0xC9910739, 0x0D39A2D051A30C2C, 0x495CD68A647C7A22),
    18: (0x16B53F56, 0x5E88116E, 0x33E84A4333B2B2EB, 0x2325A30CCA1A66DD),
    19: (0x858FC8EA, 0x63826A8F, 0xE91C6EF31FC08F82, 0x06809662799B7D6F),
    20: (0x38374A35, 0xC691A55A, 0x5F8C68355769439E, 0x97218696C2D29602),
    21: (0x646A88D6, 0x9668CDAB, 0x42B0B8EE353AC461, 0x7FC0BB451B83A633),
    22: (0xB5CCC747, 0x96F6C6A1, 0x65C935C6978098B1, 0xC4A0DD14BF835C13),
    23: (0xCC7B3099, 0x174910FE, 0xD2460ECC840B74DD, 0x4B44E8DE7A396773),
    24: (0xA6276FF0, 0x7AD49212, 0xF75A6DEA42DC5BF4, 0x8B7C67EB59778E22),
    25: (0x221B959B, 0xA1899908, 0x52FAA43C3F20B994, 0xC4FEC92EAC2C3B8A),
    26: (0x3F2F5961, 0x6A936E6B, 0x8DB7831EC345F9A3, 0x2C2A80BCAD321466),
    27: (0x9501BDDD, 0x61A4E18B, 0x88945AA08051FC2D, 0x3401AF8EF28FD410),
    28: (0xDA976167, 0x261F77CF, 0x64CD9E8C96A9E2DD, 0x8160FB8C20B48287),
    29: (0x249CC065, 0xC8EC8904, 0x8C8F345B634AC2B9, 0x5A327C78E4AD6678),
    30: (0x36BC3693, 0xA2800E16, 0xE2677241D4C46CAF, 0xB1B2B51C93AF4866),
    31: (0x5F40E562, 0x5C0C3350, 0x299B39A290E6D783, 0xDA673D5FEB5C1D79),
    32: (0xD89829EC, 0xA5C44467, 0x18B216492BB44B70, 0xB3F33BDF93ADE409),
    33: (0x31A427E5, 0x0DE5B1F9, 0x55C8DC3E578F5B59, 0xE92C292F64BC3071),
}

# (data, seed, MurmurHash3_x86_32) from Appleby's test strings
MURMUR3 = [
    (b"", 0, 0),
    (b"", 1, 0x514E28B7),
    (b"", 0xFFFFFFFF, 0x81F16F39),
    (b"\xff\xff\xff\xff", 0, 0x76293B50),
    (b"\x21\x43\x65\x87", 0, 0xF55B516B),
    (b"\x21\x43\x65\x87", 0x5082EDEE, 0x2362F9DE),
    (b"\x21\x43\x65", 0, 0x7E4A8634),
    (b"\x21\x43", 0, 0xA0F7B07A),
    (b"\x21", 0, 0x72661CF4),
    (b"\x00\x00\x00\x00", 0, 0x2362F9DE),
    (b"\x00\x00\x00", 0, 0x85F0B427),
    (b"\x00\x00", 0, 0x30F4C306),
    (b"\x00", 0, 0x514E28B7),
    (b"aaaa", 0x9747B28C, 0x5A97808A),
    (b"aaa", 0x9747B28C, 0x283E0130),
    (b"aa", 0x9747B28C, 0x5D211726),
    (b"a", 0x9747B28C, 0x7FA09EA6),
    (b"abcd", 0x9747B28C, 0xF0478627),
    (b"abc", 0x9747B28C, 0xC84A62DD),
    (b"ab", 0x9747B28C, 0x74875592),
    (b"Hello, world!", 0x9747B28C, 0x24884CBA),
    ("ππππππππ".encode(), 0x9747B28C, 0xD58063C1),
    (b"a" * 256, 0x9747B28C, 0x37405BDC),
]

SPLITMIX64_SEED_1234567 = (
    6457827717110365317,
    3203168211198807973,
    9817491932198370423,
    4593380528125082431,
    16408922859458223821,
)


@kernel
def murmur3_each(x: Vector[T.u32], seed: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = murmur3_32(x[i], seed[i])


@kernel
def xxh32_each(x: Vector[T.u32], seed: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = xxh32(x[i], seed[i])


@kernel
def xxh64_each(x: Vector[T.u64], seed: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(x.shape[0]):
        out[i] = xxh64(x[i], seed[i])


@kernel
def xxh64_range_each(
    data: Vector[T.u8], start: Vector[T.u32], stop: Vector[T.u32], seed: Vector[T.u64], out: Vector[T.u64]
) -> None:
    for i in items(out.shape[0]):
        out[i] = xxh64_bytes(data, start[i], stop[i], seed[i])


@kernel
def murmur3_range_each(
    data: Vector[T.u8], start: Vector[T.u32], stop: Vector[T.u32], seed: Vector[T.u32], out: Vector[T.u32]
) -> None:
    for i in items(out.shape[0]):
        out[i] = murmur3_32_bytes(data, start[i], stop[i], seed[i])


@kernel
def xxh32_range_each(
    data: Vector[T.u8], start: Vector[T.u32], stop: Vector[T.u32], seed: Vector[T.u32], out: Vector[T.u32]
) -> None:
    for i in items(out.shape[0]):
        out[i] = xxh32_bytes(data, start[i], stop[i], seed[i])


@kernel
def splitmix64_each(x: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(x.shape[0]):
        out[i] = splitmix64(x[i])


@kernel
def murmur3_of_bytes(data: Vector[T.u8], out: Vector[T.u32]) -> None:
    out[0] = murmur3_32(data, 0)


@kernel
def xxh32_of_bytes(data: Vector[T.u8], out: Vector[T.u32]) -> None:
    out[0] = xxh32(data, 0)


def _rotl32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & M32


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & M64


def _fmix32(h: int) -> int:
    h ^= h >> 16
    h = h * 0x85EBCA6B & M32
    h ^= h >> 13
    h = h * 0xC2B2AE35 & M32
    return h ^ (h >> 16)


def ref_murmur3_32(data: bytes, seed: int) -> int:
    """MurmurHash3_x86_32 as SMHasher's MurmurHash3.cpp computes it: 4-byte blocks, then the tail, then fmix32."""
    h = seed & M32
    blocks = len(data) // 4
    for b in range(blocks):
        k = _rotl32(int.from_bytes(data[4 * b : 4 * b + 4], "little") * MURMUR_C1 & M32, 15) * MURMUR_C2 & M32
        h = (_rotl32(h ^ k, 13) * 5 + 0xE6546B64) & M32
    tail = data[4 * blocks :]
    if tail:
        k = int.from_bytes(tail, "little")
        h ^= _rotl32(k * MURMUR_C1 & M32, 15) * MURMUR_C2 & M32
    return _fmix32(h ^ len(data))


def ref_xxh32(data: bytes, seed: int) -> int:
    """XXH32 from the xxHash specification: four 16-byte stripes when the input is 16 bytes or more, then 4-byte
    words, then single bytes, then the avalanche."""
    n = len(data)
    i = 0
    if n >= 16:
        v = [(seed + PRIME32_1 + PRIME32_2) & M32, (seed + PRIME32_2) & M32, seed & M32, (seed - PRIME32_1) & M32]
        while i + 16 <= n:
            for j in range(4):
                lane = int.from_bytes(data[i + 4 * j : i + 4 * j + 4], "little")
                v[j] = _rotl32((v[j] + lane * PRIME32_2) & M32, 13) * PRIME32_1 & M32
            i += 16
        h = (_rotl32(v[0], 1) + _rotl32(v[1], 7) + _rotl32(v[2], 12) + _rotl32(v[3], 18)) & M32
    else:
        h = (seed + PRIME32_5) & M32
    h = (h + n) & M32
    while i + 4 <= n:
        h = _rotl32((h + int.from_bytes(data[i : i + 4], "little") * PRIME32_3) & M32, 17) * PRIME32_4 & M32
        i += 4
    while i < n:
        h = _rotl32((h + data[i] * PRIME32_5) & M32, 11) * PRIME32_1 & M32
        i += 1
    h ^= h >> 15
    h = h * PRIME32_2 & M32
    h ^= h >> 13
    h = h * PRIME32_3 & M32
    return h ^ (h >> 16)


def _round64(acc: int, lane: int) -> int:
    return _rotl64((acc + lane * PRIME64_2) & M64, 31) * PRIME64_1 & M64


def _merge64(acc: int, value: int) -> int:
    return ((acc ^ _round64(0, value)) * PRIME64_1 + PRIME64_4) & M64


def ref_xxh64(data: bytes, seed: int) -> int:
    """XXH64 from the xxHash specification: four 32-byte stripes when the input is 32 bytes or more, merged, then
    8-byte words, one 4-byte word, single bytes and the avalanche."""
    n = len(data)
    i = 0
    if n >= 32:
        v = [(seed + PRIME64_1 + PRIME64_2) & M64, (seed + PRIME64_2) & M64, seed & M64, (seed - PRIME64_1) & M64]
        while i + 32 <= n:
            for j in range(4):
                v[j] = _round64(v[j], int.from_bytes(data[i + 8 * j : i + 8 * j + 8], "little"))
            i += 32
        h = (_rotl64(v[0], 1) + _rotl64(v[1], 7) + _rotl64(v[2], 12) + _rotl64(v[3], 18)) & M64
        for value in v:
            h = _merge64(h, value)
    else:
        h = (seed + PRIME64_5) & M64
    h = (h + n) & M64
    while i + 8 <= n:
        h = (_rotl64(h ^ _round64(0, int.from_bytes(data[i : i + 8], "little")), 27) * PRIME64_1 + PRIME64_4) & M64
        i += 8
    if i + 4 <= n:
        h = (_rotl64(h ^ int.from_bytes(data[i : i + 4], "little") * PRIME64_1 & M64, 23) * PRIME64_2 + PRIME64_3) & M64
        i += 4
    while i < n:
        h = _rotl64(h ^ data[i] * PRIME64_5 & M64, 11) * PRIME64_1 & M64
        i += 1
    h ^= h >> 33
    h = h * PRIME64_2 & M64
    h ^= h >> 29
    h = h * PRIME64_3 & M64
    return h ^ (h >> 32)


def ref_splitmix64(x: int) -> int:
    """Vigna's splitmix64 step: the increment by the golden ratio, then the two-multiply output mix."""
    z = (x + GOLDEN) & M64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & M64
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & M64
    return z ^ (z >> 31)


def sanity_buffer(n: int) -> bytes:
    """The first n bytes of the xxHash sanity buffer: each byte is the top byte of a stream that starts at PRIME32."""
    stream = 2654435761
    out = bytearray()
    for _ in range(n):
        out.append(stream >> 56)
        stream = stream * SANITY_MULTIPLIER & M64
    return bytes(out)


def assert_references_match_the_published_vectors() -> None:
    """Each reference reproduces every published value it is compared with; a failure here is a reference defect."""
    buffer = sanity_buffer(33)
    for n, (x32, x32_seeded, x64, x64_seeded) in SANITY.items():
        assert ref_xxh32(buffer[:n], 0) == x32, ("xxh32 length", n)
        assert ref_xxh32(buffer[:n], PRIME32) == x32_seeded, ("xxh32 seeded length", n)
        assert ref_xxh64(buffer[:n], 0) == x64, ("xxh64 length", n)
        assert ref_xxh64(buffer[:n], PRIME32) == x64_seeded, ("xxh64 seeded length", n)
    for data, seed, value in MURMUR3:
        assert ref_murmur3_32(data, seed) == value, ("murmur3", data, seed)
    verification = ref_murmur3_32(
        b"".join(ref_murmur3_32(bytes(range(i)), 256 - i).to_bytes(4, "little") for i in range(256)), 0
    )
    assert verification == 0xB0F57EE3, hex(verification)
    keys = [(1234567 + k * GOLDEN) & M64 for k in range(5)]
    assert tuple(ref_splitmix64(key) for key in keys) == SPLITMIX64_SEED_1234567


def _random_words(seed: int, count: int, bits: int) -> np.ndarray:
    """`count` seeded uniform words of `bits` bits, in the unsigned dtype of that width."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, (1 << bits) - 1, count, dtype=np.uint64, endpoint=True).astype(f"uint{bits}")


def test_murmur3_32_matches_the_published_vectors_on_every_device() -> None:
    assert_references_match_the_published_vectors()
    published = [(int.from_bytes(data, "little"), seed, value) for data, seed, value in MURMUR3 if len(data) == 4]
    keys = np.concatenate([np.array([k for k, _, _ in published], np.uint32), _random_words(801, 4096, 32)])
    seeds = np.concatenate([np.array([s for _, s, _ in published], np.uint32), _random_words(802, 4096, 32)])
    want = np.array(
        [ref_murmur3_32(int(k).to_bytes(4, "little"), int(s)) for k, s in zip(keys, seeds, strict=True)], np.uint32
    )
    for device in krn.devices():
        out = np.zeros_like(keys)
        murmur3_each[device](keys, seeds, out, launch=Items(keys.size))
        assert np.array_equal(out, want), ("murmur3_32", device)
        assert out[: len(published)].tolist() == [value for _, _, value in published], ("murmur3_32 published", device)


def test_xxh32_key_form_matches_the_sanity_table_on_every_device() -> None:
    assert_references_match_the_published_vectors()
    key = int.from_bytes(sanity_buffer(4), "little")
    published = [(key, 0, SANITY[4][0]), (key, PRIME32, SANITY[4][1])]
    keys = np.concatenate([np.array([k for k, _, _ in published], np.uint32), _random_words(811, 4096, 32)])
    seeds = np.concatenate([np.array([s for _, s, _ in published], np.uint32), _random_words(812, 4096, 32)])
    want = np.array(
        [ref_xxh32(int(k).to_bytes(4, "little"), int(s)) for k, s in zip(keys, seeds, strict=True)], np.uint32
    )
    for device in krn.devices():
        out = np.zeros_like(keys)
        xxh32_each[device](keys, seeds, out, launch=Items(keys.size))
        assert np.array_equal(out, want), ("xxh32", device)
        assert out[:2].tolist() == [SANITY[4][0], SANITY[4][1]], ("xxh32 published", device)


def test_xxh64_key_form_matches_the_sanity_table_on_every_device() -> None:
    assert_references_match_the_published_vectors()
    key = int.from_bytes(sanity_buffer(8), "little")
    published = [(key, 0, SANITY[8][2]), (key, PRIME32, SANITY[8][3])]
    keys = np.concatenate([np.array([k for k, _, _ in published], np.uint64), _random_words(821, 4096, 64)])
    seeds = np.concatenate([np.array([s for _, s, _ in published], np.uint64), _random_words(822, 4096, 64)])
    want = np.array(
        [ref_xxh64(int(k).to_bytes(8, "little"), int(s)) for k, s in zip(keys, seeds, strict=True)], np.uint64
    )
    for device in krn.devices():
        out = np.zeros_like(keys)
        xxh64_each[device](keys, seeds, out, launch=Items(keys.size))
        assert np.array_equal(out, want), ("xxh64", device)
        assert out[:2].tolist() == [SANITY[8][2], SANITY[8][3]], ("xxh64 published", device)


def test_xxh64_bytes_matches_the_sanity_table_for_lengths_0_to_33_on_every_device() -> None:
    assert_references_match_the_published_vectors()
    data = np.frombuffer(sanity_buffer(33), np.uint8).copy()
    rows = [(n, 0, SANITY[n][2]) for n in range(34)] + [(n, PRIME32, SANITY[n][3]) for n in range(34)]
    start = np.zeros(len(rows), np.uint32)
    stop = np.array([n for n, _, _ in rows], np.uint32)
    seed = np.array([s for _, s, _ in rows], np.uint64)
    want = np.array([value for _, _, value in rows], np.uint64)
    for device in krn.devices():
        out = np.zeros(len(rows), np.uint64)
        xxh64_range_each[device](data, start, stop, seed, out, launch=Items(len(rows)))
        assert np.array_equal(out, want), ("xxh64_bytes sanity", device)


def test_xxh64_bytes_matches_the_reference_at_offsets_0_to_3_on_every_device() -> None:
    assert_references_match_the_published_vectors()
    rng = np.random.default_rng(803)
    data = rng.integers(0, 256, 64, dtype=np.uint8)
    seeds = [0, PRIME32, M64, int(rng.integers(0, M64, dtype=np.uint64, endpoint=True))]
    rows = [(at, n, seed) for at in range(4) for n in range(34) for seed in seeds]
    start = np.array([at for at, _, _ in rows], np.uint32)
    stop = np.array([at + n for at, n, _ in rows], np.uint32)
    seed_array = np.array([s for _, _, s in rows], np.uint64)
    want = np.array([ref_xxh64(data[at : at + n].tobytes(), seed) for at, n, seed in rows], np.uint64)
    for device in krn.devices():
        out = np.zeros(len(rows), np.uint64)
        xxh64_range_each[device](data, start, stop, seed_array, out, launch=Items(len(rows)))
        assert np.array_equal(out, want), ("xxh64_bytes offsets", device)


def test_splitmix64_matches_the_published_sequence_on_every_device() -> None:
    assert_references_match_the_published_vectors()
    published = [(1234567 + k * GOLDEN) & M64 for k in range(5)]
    seed0_stream = [(k * GOLDEN) & M64 for k in range(34)]
    keys = np.array(published + seed0_stream, np.uint64)
    keys = np.concatenate([keys, _random_words(831, 4096, 64)])
    want = np.array([ref_splitmix64(int(k)) for k in keys], np.uint64)
    for device in krn.devices():
        out = np.zeros_like(keys)
        splitmix64_each[device](keys, out, launch=Items(keys.size))
        assert np.array_equal(out, want), ("splitmix64", device)
        assert out[:5].tolist() == list(SPLITMIX64_SEED_1234567), ("splitmix64 published", device)


def test_murmur3_32_and_xxh32_refuse_a_byte_array_by_name_on_every_device() -> None:
    data = np.frombuffer(b"0123456789", np.uint8).copy()
    for device in krn.devices():
        for hash_of_bytes in (murmur3_of_bytes, xxh32_of_bytes):
            with pytest.raises(CaptureError, match="tensor: `x`"):
                hash_of_bytes[device](data, np.zeros(1, np.uint32), launch=Items(1))


def test_xxh32_bytes_matches_the_sanity_table_for_lengths_0_to_33_on_every_device() -> None:
    assert_references_match_the_published_vectors()
    data = np.frombuffer(sanity_buffer(33), np.uint8).copy()
    rows = [(n, 0, SANITY[n][0]) for n in range(34)] + [(n, PRIME32, SANITY[n][1]) for n in range(34)]
    start = np.zeros(len(rows), np.uint32)
    stop = np.array([n for n, _, _ in rows], np.uint32)
    seed = np.array([s for _, s, _ in rows], np.uint32)
    want = np.array([value for _, _, value in rows], np.uint32)
    for device in krn.devices():
        out = np.zeros(len(rows), np.uint32)
        xxh32_range_each[device](data, start, stop, seed, out, launch=Items(len(rows)))
        assert np.array_equal(out, want), ("xxh32_bytes sanity", device)


def test_xxh32_bytes_matches_the_reference_at_offsets_0_to_3_on_every_device() -> None:
    rng = np.random.default_rng(811)
    data = rng.integers(0, 256, 64, dtype=np.uint8)
    seeds = [0, PRIME32, M32, int(rng.integers(0, M32, dtype=np.uint32, endpoint=True))]
    rows = [(at, n, seed) for at in range(4) for n in range(34) for seed in seeds]
    start = np.array([at for at, _, _ in rows], np.uint32)
    stop = np.array([at + n for at, n, _ in rows], np.uint32)
    seed_array = np.array([s for _, _, s in rows], np.uint32)
    want = np.array([ref_xxh32(data[at : at + n].tobytes(), seed) for at, n, seed in rows], np.uint32)
    for device in krn.devices():
        out = np.zeros(len(rows), np.uint32)
        xxh32_range_each[device](data, start, stop, seed_array, out, launch=Items(len(rows)))
        assert np.array_equal(out, want), ("xxh32_bytes offsets", device)


def test_murmur3_32_bytes_matches_the_reference_at_offsets_0_to_3_on_every_device() -> None:
    rng = np.random.default_rng(823)
    data = rng.integers(0, 256, 64, dtype=np.uint8)
    seeds = [0, PRIME32, M32, int(rng.integers(0, M32, dtype=np.uint32, endpoint=True))]
    rows = [(at, n, seed) for at in range(4) for n in range(34) for seed in seeds]
    start = np.array([at for at, _, _ in rows], np.uint32)
    stop = np.array([at + n for at, n, _ in rows], np.uint32)
    seed_array = np.array([s for _, _, s in rows], np.uint32)
    want = np.array([ref_murmur3_32(data[at : at + n].tobytes(), seed) for at, n, seed in rows], np.uint32)
    for device in krn.devices():
        out = np.zeros(len(rows), np.uint32)
        murmur3_range_each[device](data, start, stop, seed_array, out, launch=Items(len(rows)))
        assert np.array_equal(out, want), ("murmur3_32_bytes offsets", device)


def test_murmur3_32_bytes_matches_the_published_vectors_on_every_device() -> None:
    """Published MurmurHash3 x86_32 values on byte strings, the four of the SMHasher verification set that the test
    checks (seed 0 on the empty string and the pangram; seeds 0x9747b28c on "Hello, world!" and the pangram). Each
    value was also confirmed against the mmh3 package (mmh3.hash with signed=False)."""
    vectors = [
        (b"", 0x00000000, 0x00000000),
        (b"The quick brown fox jumps over the lazy dog", 0x00000000, 0x2E4FF723),
        (b"Hello, world!", 0x9747B28C, 0x24884CBA),
        (b"The quick brown fox jumps over the lazy dog", 0x9747B28C, 0x2FA826CD),
    ]
    data = np.frombuffer(b"".join(text for text, _, _ in vectors), np.uint8).copy()
    offsets = np.cumsum([0] + [len(text) for text, _, _ in vectors])
    start = offsets[:-1].astype(np.uint32)
    stop = offsets[1:].astype(np.uint32)
    seed = np.array([s for _, s, _ in vectors], np.uint32)
    want = np.array([value for _, _, value in vectors], np.uint32)
    for device in krn.devices():
        out = np.zeros(len(vectors), np.uint32)
        murmur3_range_each[device](data, start, stop, seed, out, launch=Items(len(vectors)))
        assert np.array_equal(out, want), ("murmur3_32_bytes published", device, out.tolist())
