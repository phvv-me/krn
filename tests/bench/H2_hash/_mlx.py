"""Hashing at scale in MLX: the NumPy version's steps on MLX uint32 and uint64 arrays, which wrap, evaluated before
the result is returned. The CRC is affine over GF(2): each block's is the XOR of what its bytes add, gathered from a
table of every position, and the CRC of as many zero bytes. MD5 and SHA-256 pad every row alike, then run their rounds
on one column of uint32 words for all rows at once."""

import zlib
from functools import cache, partial
from operator import rshift

import mlx.core as mx
import numpy as np
from kbench import setup

from tests.bench.H2_hash.arrays import XXH64, crc_positions, xor_columns
from tests.bench.H2_hash.common import PRIME32, PRIME64
from tests.bench.H2_hash.digests import Digests

CHUNK = 256


def u32(value: int) -> mx.array:
    return mx.array(np.uint32(value % (1 << 32)))


def u64(value: int) -> mx.array:
    return mx.array(np.uint64(value % (1 << 64)))


P32 = tuple(u32(p) for p in PRIME32)
P64 = tuple(u64(p) for p in PRIME64)


def _rotl(value: mx.array, shift: int) -> mx.array:
    word = u64 if value.dtype == mx.uint64 else u32
    return (value << word(shift)) | (value >> word(8 * value.itemsize - shift))


def _mix(value: mx.array, shifts: tuple[int, ...], multipliers: tuple[mx.array, ...]) -> mx.array:
    word = u64 if value.dtype == mx.uint64 else u32
    for shift, multiplier in zip(shifts, multipliers, strict=False):
        value = (value ^ (value >> word(shift))) * multiplier
    return value ^ (value >> word(shifts[-1]))


def _murmur3_32(keys: mx.array, seed: int) -> mx.array:
    scrambled = _rotl(keys * u32(0xCC9E2D51), 15) * u32(0x1B873593)
    state = (_rotl(u32(seed) ^ scrambled, 13) * u32(5) + u32(0xE6546B64)) ^ u32(4)
    return _mix(state, (16, 13, 16), (u32(0x85EBCA6B), u32(0xC2B2AE35)))


def _xxh32(keys: mx.array, seed: int) -> mx.array:
    state = _rotl(keys * P32[2] + u32(seed + 0x165667B1 + 4), 17) * P32[3]
    return _mix(state, (15, 13, 16), (P32[1], P32[2]))


def _both_seeds(keys: mx.array, seed: int) -> mx.array:
    hashes = [hashed(keys, by) for by in (0, seed) for hashed in (_murmur3_32, _xxh32)]
    return mx.stack(hashes, axis=1)


def _as_words(block: mx.array, size: int) -> mx.array:
    return mx.contiguous(block).view({1: mx.uint8, 4: mx.uint32, 8: mx.uint64}[size]).astype(mx.uint64)


_XXH64 = XXH64(P64, _rotl, rshift, _as_words)


def _xxh64(x: mx.array, seed: int) -> mx.array:
    return _XXH64.key(x, mx.full((len(x),), u64(seed)))


def _xxh64_rows(x: mx.array, seed: int) -> mx.array:
    return _XXH64.rows(x, mx.full((len(x),), u64(seed)))


@cache
def _positions(length: int) -> mx.array:
    return mx.array(crc_positions(length))


def _crc32_blocks(blocks: mx.array, seed: int) -> mx.array:
    """The CRC-32 of each block: its bytes' contributions gathered a chunk at a time and folded by XOR."""
    length = blocks.shape[1]
    positions = _positions(length)
    crc = mx.zeros((blocks.shape[0],), mx.uint32)
    for start in range(0, length, CHUNK):
        stop = min(start + CHUNK, length)
        part = positions[mx.arange(start, stop)[None, :], blocks[:, start:stop].astype(mx.int32)]
        crc = xor_columns(crc, part)
    return crc ^ u32(zlib.crc32(bytes(length), seed))


def _column(like: mx.array, value: int) -> mx.array:
    return mx.full((len(like),), value, dtype=mx.uint32)


def _message(rows: mx.array, tail: bytes) -> mx.array:
    tail_bytes = mx.broadcast_to(mx.array(np.frombuffer(tail, np.uint8)), (len(rows), len(tail)))
    return mx.concatenate([rows, tail_bytes], axis=1).astype(mx.uint32)


_DIGESTS = Digests(_column, partial(mx.stack, axis=1), _message)


def _md5_rows(rows: mx.array, _: int) -> mx.array:
    return _DIGESTS.md5(rows)


def _sha256_rows(rows: mx.array, _: int) -> mx.array:
    return _DIGESTS.sha256(rows)


HASHES = {
    "both_seeds": _both_seeds,
    "murmur3_32": _murmur3_32,
    "xxh32": _xxh32,
    "xxh64": _xxh64,
    "xxh64_rows": _xxh64_rows,
    "crc32_blocks": _crc32_blocks,
    "md5_rows": _md5_rows,
    "sha256_rows": _sha256_rows,
}


def _hashed(name: str, x: mx.array, seed: int) -> mx.array:
    hashes = HASHES[name](x, seed)
    mx.eval(hashes)
    return hashes


@setup
def check(data, bench):
    (x,) = data.inputs
    hashes = np.array(bench(_hashed)(data.params["hash"], mx.array(x), data.params["seed"]))
    wide = hashes.dtype == np.uint64
    data.check((hashes.view(np.uint32).reshape(len(x), 2) if wide else hashes).astype(np.float64))
