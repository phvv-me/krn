"""Hashing at scale in CuPy: the NumPy version's steps on CuPy uint32 and uint64 arrays, which wrap. The CRC is affine
over GF(2): each block's is the XOR of what its bytes add, gathered from a table of every position, and the CRC of as
many zero bytes. MD5 and SHA-256 pad every row alike, then run their rounds on one column of uint32 words for all rows
at once. The stream is synchronized before the result is returned."""

import zlib
from functools import cache, partial
from operator import rshift

import cupy as cp
import numpy as np
import pytest
from kbench import setup

from tests.bench.H2_hash.arrays import XXH64, crc_positions, xor_columns
from tests.bench.H2_hash.common import PRIME32, PRIME64
from tests.bench.H2_hash.digests import Digests

U32, U64 = np.uint32, np.uint64
P32 = tuple(U32(p) for p in PRIME32)
P64 = tuple(U64(p) for p in PRIME64)
CHUNK = 256


def _rotl(value: cp.ndarray, shift: int) -> cp.ndarray:
    kind = value.dtype.type
    return (value << kind(shift)) | (value >> kind(8 * value.dtype.itemsize - shift))


def _mix(value: cp.ndarray, shifts: tuple[int, ...], multipliers: tuple[np.integer, ...]) -> cp.ndarray:
    kind = value.dtype.type
    for shift, multiplier in zip(shifts, multipliers, strict=False):
        value = (value ^ (value >> kind(shift))) * multiplier
    return value ^ (value >> kind(shifts[-1]))


def _murmur3_32(keys: cp.ndarray, seed: int) -> cp.ndarray:
    scrambled = _rotl(keys * U32(0xCC9E2D51), 15) * U32(0x1B873593)
    state = (_rotl(U32(seed) ^ scrambled, 13) * U32(5) + U32(0xE6546B64)) ^ U32(4)
    return _mix(state, (16, 13, 16), (U32(0x85EBCA6B), U32(0xC2B2AE35)))


def _xxh32(keys: cp.ndarray, seed: int) -> cp.ndarray:
    state = _rotl(keys * P32[2] + (U32(seed) + P32[4] + U32(4)), 17) * P32[3]
    return _mix(state, (15, 13, 16), (P32[1], P32[2]))


def _both_seeds(keys: cp.ndarray, seed: int) -> cp.ndarray:
    hashes = [hashed(keys, by) for by in (0, seed) for hashed in (_murmur3_32, _xxh32)]
    return cp.stack(hashes, axis=1)


def _as_words(block: cp.ndarray, size: int) -> cp.ndarray:
    return cp.ascontiguousarray(block).view({1: cp.uint8, 4: cp.uint32, 8: cp.uint64}[size]).astype(U64, copy=False)


_XXH64 = XXH64(P64, _rotl, rshift, _as_words)


def _xxh64(x: cp.ndarray, seed: int) -> cp.ndarray:
    return _XXH64.key(x, cp.full(len(x), seed, dtype=U64))


def _xxh64_rows(x: cp.ndarray, seed: int) -> cp.ndarray:
    return _XXH64.rows(x, cp.full(len(x), seed, dtype=U64))


@cache
def _positions(length: int, device: int) -> cp.ndarray:
    with cp.cuda.Device(device):
        return cp.asarray(crc_positions(length))


def _crc32_blocks(blocks: cp.ndarray, seed: int) -> cp.ndarray:
    """The CRC-32 of each block: its bytes' contributions gathered a chunk at a time and folded by XOR."""
    length = blocks.shape[1]
    positions = _positions(length, blocks.device.id)
    crc = cp.zeros(blocks.shape[0], U32)
    for start in range(0, length, CHUNK):
        stop = min(start + CHUNK, length)
        part = positions[cp.arange(start, stop), blocks[:, start:stop]]
        crc = xor_columns(crc, part)
    return crc ^ U32(zlib.crc32(bytes(length), seed))


def _column(like: cp.ndarray, value: int) -> cp.ndarray:
    return cp.full(len(like), value, dtype=U32)


def _message(rows: cp.ndarray, tail: bytes) -> cp.ndarray:
    tail_bytes = cp.broadcast_to(cp.asarray(np.frombuffer(tail, np.uint8)), (len(rows), len(tail)))
    return cp.concatenate([rows, tail_bytes], axis=1).astype(U32)


_DIGESTS = Digests(_column, partial(cp.stack, axis=1), _message)


def _md5_rows(rows: cp.ndarray, _: int) -> cp.ndarray:
    return _DIGESTS.md5(rows)


def _sha256_rows(rows: cp.ndarray, _: int) -> cp.ndarray:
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


def _hashed(name: str, x: cp.ndarray, seed: int) -> cp.ndarray:
    hashes = HASHES[name](x, seed)
    cp.cuda.Stream.null.synchronize()
    return hashes


@setup
def check(data, bench):
    if not cp.cuda.is_available():
        pytest.skip("unsupported: cupy needs a CUDA device here")
    (x,) = data.inputs
    hashes = cp.asnumpy(bench(_hashed)(data.params["hash"], cp.asarray(x), data.params["seed"]))
    data.check((hashes.view(U32).reshape(len(x), 2) if hashes.dtype == U64 else hashes).astype(np.float64))
