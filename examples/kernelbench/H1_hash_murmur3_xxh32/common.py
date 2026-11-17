"""Correctness folder H1: murmur3_32 and xxh32 of one four-byte key, from the published algorithms, in Python integers.

A key hashes as its four little-endian bytes, with its own seed. MurmurHash3_x86_32 (Austin Appleby) and XXH32 (Yann
Collet) reduce to these steps for a four-byte input: one 32-bit block, no tail, then the finalizer. Every product wraps
to 32 bits. The reference has one row per key, in the columns murmur3 at seed 0, xxh32 at seed 0, murmur3 at seed
0x9E3779B1 and xxh32 at seed 0x9E3779B1.
"""

import numpy as np

M32 = 0xFFFFFFFF
MURMUR_C1, MURMUR_C2 = 0xCC9E2D51, 0x1B873593
PRIME32_1, PRIME32_2, PRIME32_3, PRIME32_4, PRIME32_5 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1


def rotl(value: int, shift: int) -> int:
    """A 32-bit left rotation."""
    return ((value << shift) | (value >> (32 - shift))) & M32


def murmur3_32(key: int, seed: int) -> int:
    """MurmurHash3_x86_32 of the four bytes of a key: one block, length 4, then the finalizer."""
    k = (rotl((key * MURMUR_C1) & M32, 15) * MURMUR_C2) & M32
    h = (rotl(seed ^ k, 13) * 5 + 0xE6546B64) & M32
    h ^= 4
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M32
    return h ^ (h >> 16)


def xxh32(key: int, seed: int) -> int:
    """XXH32 of the four bytes of a key: the short-input start, one lane, then the avalanche."""
    h = (seed + PRIME32_5 + 4) & M32
    h = (rotl((h + key * PRIME32_3) & M32, 17) * PRIME32_4) & M32
    h ^= h >> 15
    h = (h * PRIME32_2) & M32
    h ^= h >> 13
    h = (h * PRIME32_3) & M32
    return h ^ (h >> 16)


def reference(keys: np.ndarray) -> np.ndarray:
    """The murmur3 and xxh32 hash of each key at each seed: shape (keys, 4), float64 holding exact 32-bit words."""
    rows = [(murmur3_32(k, 0), xxh32(k, 0), murmur3_32(k, PRIME32_1), xxh32(k, PRIME32_1)) for k in map(int, keys)]
    return np.array(rows, np.float64)
