"""Hashing at scale in NumPy: the published steps on whole uint32 and uint64 vectors, which wrap, one column of words
at a time for the rows; zlib.crc32 for each block, and Python's hashlib for each row of MD5 and SHA-256."""

import hashlib
import zlib
from operator import rshift

import numpy as np
from kbench import setup

from tests.bench.H2_hash.arrays import XXH64
from tests.bench.H2_hash.common import PRIME32, PRIME64

U32, U64 = np.uint32, np.uint64
P32 = tuple(U32(p) for p in PRIME32)
P64 = tuple(U64(p) for p in PRIME64)


def _rotl(value: np.ndarray, shift: int) -> np.ndarray:
    kind = value.dtype.type
    return (value << kind(shift)) | (value >> kind(8 * value.dtype.itemsize - shift))


def _mix(value: np.ndarray, shifts: tuple[int, ...], multipliers: tuple[np.integer, ...]) -> np.ndarray:
    kind = value.dtype.type
    for shift, multiplier in zip(shifts, multipliers, strict=False):
        value = (value ^ (value >> kind(shift))) * multiplier
    return value ^ (value >> kind(shifts[-1]))


def _murmur3_32(keys: np.ndarray, seed: int) -> np.ndarray:
    scrambled = _rotl(keys * U32(0xCC9E2D51), 15) * U32(0x1B873593)
    state = (_rotl(U32(seed) ^ scrambled, 13) * U32(5) + U32(0xE6546B64)) ^ U32(4)
    return _mix(state, (16, 13, 16), (U32(0x85EBCA6B), U32(0xC2B2AE35)))


def _xxh32(keys: np.ndarray, seed: int) -> np.ndarray:
    state = _rotl(U32(seed) + P32[4] + U32(4) + keys * P32[2], 17) * P32[3]
    return _mix(state, (15, 13, 16), (P32[1], P32[2]))


def _as_words(block: np.ndarray, size: int) -> np.ndarray:
    return np.ascontiguousarray(block).view({1: "u1", 4: "<u4", 8: "<u8"}[size]).astype(U64, copy=False)


_XXH64 = XXH64(P64, _rotl, rshift, _as_words)


def _xxh64(x: np.ndarray, seed: int) -> np.ndarray:
    return _XXH64.key(x, np.full(len(x), seed, dtype=U64))


def _xxh64_rows(x: np.ndarray, seed: int) -> np.ndarray:
    return _XXH64.rows(x, np.full(len(x), seed, dtype=U64))


def _digests(name: str, order: str):
    """The digest of each row by Python's hashlib: a uint32 array of (rows, words) in the byte `order`."""

    def digested(rows: np.ndarray, _: int) -> np.ndarray:
        """Digests of `rows` (shape (rows, width), dtype uint8) as words: shape (rows, words), dtype uint32."""
        words = hashlib.new(name, usedforsecurity=False).digest_size // 4
        digests = (hashlib.new(name, row.tobytes(), usedforsecurity=False).digest() for row in rows)
        return np.fromiter(
            (np.frombuffer(digest, order) for digest in digests), dtype=np.dtype((U32, (words,))), count=len(rows)
        )

    return digested


def _crc32_blocks(blocks: np.ndarray, seed: int) -> np.ndarray:
    """zlib's CRC-32 of each block, continuing the running value `seed`."""
    return np.array([zlib.crc32(block, seed) for block in blocks], np.uint32)


HASHES = {
    "murmur3_32": _murmur3_32,
    "xxh32": _xxh32,
    "xxh64": _xxh64,
    "xxh64_rows": _xxh64_rows,
    "crc32_blocks": _crc32_blocks,
    "md5_rows": _digests("md5", "<u4"),
    "sha256_rows": _digests("sha256", ">u4"),
}


@setup
def check(data, bench):
    (x,) = data.inputs
    with np.errstate(over="ignore"):
        hashes = bench(HASHES[data.params["hash"]])(x, data.params["seed"])
    data.check((hashes.view(U32).reshape(len(x), 2) if hashes.dtype == U64 else hashes).astype(np.float64))
