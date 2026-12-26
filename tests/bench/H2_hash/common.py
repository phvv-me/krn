"""Hashing at scale: the published algorithms in Python integers, one key, row or block at a time.

MurmurHash3 x86_32 and XXH32 of a four-byte key reduce to one block or lane and the finalizer; XXH64 is written for
any length, so it serves the eight-byte keys and the rows; the CRC-32 is zlib's, and MD5 and SHA-256 are Python's
hashlib. A 64-bit hash is returned as its two 32-bit halves, low first, and a digest as its 32-bit words.
"""

import hashlib
import zlib

import numpy as np

M32, M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
MURMUR_C1, MURMUR_C2 = 0xCC9E2D51, 0x1B873593
PRIME32 = (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1)
PRIME64 = (0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63, 0x27D4EB2F165667C5)


def rotl(value: int, shift: int, bits: int) -> int:
    mask = (1 << bits) - 1
    return ((value << shift) | (value >> (bits - shift))) & mask


def murmur3_32(key: int, seed: int) -> int:
    """MurmurHash3 x86_32 of the four bytes of a key: one block, length 4, then the finalizer."""
    scrambled = (rotl((key * MURMUR_C1) & M32, 15, 32) * MURMUR_C2) & M32
    state = ((rotl(seed ^ scrambled, 13, 32) * 5 + 0xE6546B64) & M32) ^ 4
    state = ((state ^ (state >> 16)) * 0x85EBCA6B) & M32
    state = ((state ^ (state >> 13)) * 0xC2B2AE35) & M32
    return state ^ (state >> 16)


def xxh32(key: int, seed: int) -> int:
    """XXH32 of the four bytes of a key: the short-input start, one lane, then the avalanche."""
    _, p2, p3, p4, p5 = PRIME32
    state = (rotl((seed + p5 + 4 + key * p3) & M32, 17, 32) * p4) & M32
    state = ((state ^ (state >> 15)) * p2) & M32
    state = ((state ^ (state >> 13)) * p3) & M32
    return state ^ (state >> 16)


def _round64(acc: int, lane: int) -> int:
    return (rotl((acc + lane * PRIME64[1]) & M64, 31, 64) * PRIME64[0]) & M64


def _stripes(data: bytes, seed: int) -> tuple[int, int]:
    """XXH64's merged state after its four lanes run over the whole stripes of `data`.

    The second value is the count of bytes the stripes read.
    """
    p1, p2, _, p4, _ = PRIME64
    lanes = [(seed + p1 + p2) & M64, (seed + p2) & M64, seed, (seed - p1) & M64]
    cursor = 0
    while cursor + 32 <= len(data):
        words = [int.from_bytes(data[cursor + 8 * i : cursor + 8 * i + 8], "little") for i in range(4)]
        lanes = [_round64(lane, word) for lane, word in zip(lanes, words, strict=True)]
        cursor += 32
    state = sum(rotl(lane, shift, 64) for lane, shift in zip(lanes, (1, 7, 12, 18), strict=True)) & M64
    for lane in lanes:
        state = ((state ^ _round64(0, lane)) * p1 + p4) & M64
    return state, cursor


def xxh64(data: bytes, seed: int) -> int:
    """XXH64 of `data`, of any length.

    The four lanes run over the whole stripes when there are any, then 8-, 4- and 1-byte steps, then the avalanche.
    """
    p1, p2, p3, p4, p5 = PRIME64
    state, cursor = _stripes(data, seed) if len(data) >= 32 else ((seed + p5) & M64, 0)
    state = (state + len(data)) & M64
    while cursor + 8 <= len(data):
        word = int.from_bytes(data[cursor : cursor + 8], "little")
        state = (rotl(state ^ _round64(0, word), 27, 64) * p1 + p4) & M64
        cursor += 8
    if cursor + 4 <= len(data):
        word = int.from_bytes(data[cursor : cursor + 4], "little")
        state = (rotl(state ^ ((word * p1) & M64), 23, 64) * p2 + p3) & M64
        cursor += 4
    for byte in data[cursor:]:
        state = (rotl(state ^ ((byte * p5) & M64), 11, 64) * p1) & M64
    state = ((state ^ (state >> 33)) * p2) & M64
    state = ((state ^ (state >> 29)) * p3) & M64
    return state ^ (state >> 32)


def _halves(word: int) -> tuple[int, int]:
    return word & M32, word >> 32


def _both(key: int, seed: int) -> tuple[int, ...]:
    return murmur3_32(key, 0), xxh32(key, 0), murmur3_32(key, seed), xxh32(key, seed)


ITEMS = {
    "both_seeds": ((4,), lambda key, seed: _both(int(key), seed)),
    "murmur3_32": ((), lambda key, seed: murmur3_32(int(key), seed)),
    "xxh32": ((), lambda key, seed: xxh32(int(key), seed)),
    "xxh64": ((2,), lambda key, seed: _halves(xxh64(int(key).to_bytes(8, "little"), seed))),
    "xxh64_rows": ((2,), lambda row, seed: _halves(xxh64(row.tobytes(), seed))),
    "crc32_blocks": ((), lambda block, seed: zlib.crc32(block.tobytes(), seed)),
    "md5_rows": ((4,), lambda row, _: np.frombuffer(hashlib.md5(row.tobytes(), usedforsecurity=False).digest(), "<u4")),
    "sha256_rows": ((8,), lambda row, _: np.frombuffer(hashlib.sha256(row.tobytes()).digest(), ">u4")),
}


def reference(x: np.ndarray, *, hash: str, seed: int) -> np.ndarray:
    """The hash of every key, row or block of `x`, a float64 array of exact 32-bit words.

    Its shape is (len(x),) for one word a hash, (len(x), 2) for a 64-bit hash, low half first, and (len(x), k) for a
    digest of k words, or for the 4 hashes of `both_seeds`: murmur3_32 and xxh32 at seed 0, then both at `seed`.
    hash: `murmur3_32` or `xxh32` of uint32 keys, `xxh64` of uint64 keys, `xxh64_rows` of the rows of a uint8 matrix,
        `crc32_blocks` of the rows of a uint8 matrix, or `md5_rows` and `sha256_rows`, the digests of its rows.
    seed: the seed of each hash, and the running value a CRC continues.
    """
    shape, hash_item = ITEMS[hash]
    return np.fromiter((hash_item(item, seed) for item in x), dtype=np.dtype((np.float64, shape)), count=len(x))
