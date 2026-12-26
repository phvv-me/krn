"""Hashing at scale in eager PyTorch, on CUDA or MPS. torch has no hash call and its unsigned tensors lack
multiplication, so a 32-bit word is held in int64 below 2^32 with every product masked back, and a 64-bit word is the
int64 of the same bits, whose products wrap alike and whose right shifts are masked to be logical. The CRC is affine
over GF(2): each block's is the XOR of what its bytes add, gathered from a table of every position, and the CRC of as
many zero bytes. MD5 and SHA-256 pad every row alike, then run their rounds on one column of words for all rows at
once, with their constants computed from their definitions."""

import zlib
from functools import cache, partial

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

from tests.bench.H2_hash.arrays import XXH64, crc_positions, xor_columns
from tests.bench.H2_hash.common import PRIME32, PRIME64
from tests.bench.H2_hash.digests import Digests

M32 = 0xFFFFFFFF
CHUNK = 256
P32, P64 = PRIME32, PRIME64


def signed(word: int) -> int:
    """The int64 of a 64-bit word's bits."""
    return word - (1 << 64) if word >= 1 << 63 else word


S64 = tuple(signed(p) for p in P64)


def _rotl32(value: torch.Tensor, shift: int) -> torch.Tensor:
    return ((value << shift) | (value >> (32 - shift))) & M32


def _shr64(value: torch.Tensor, shift: int) -> torch.Tensor:
    return (value >> shift) & ((1 << (64 - shift)) - 1)


def _rotl64(value: torch.Tensor, shift: int) -> torch.Tensor:
    return (value << shift) | _shr64(value, 64 - shift)


def _murmur3_32(keys: torch.Tensor, seed: int) -> torch.Tensor:
    scrambled = _rotl32(keys * 0xCC9E2D51 & M32, 15) * 0x1B873593 & M32
    state = (_rotl32(scrambled ^ seed, 13) * 5 + 0xE6546B64) & M32 ^ 4
    state = (state ^ (state >> 16)) * 0x85EBCA6B & M32
    state = (state ^ (state >> 13)) * 0xC2B2AE35 & M32
    return state ^ (state >> 16)


def _xxh32(keys: torch.Tensor, seed: int) -> torch.Tensor:
    state = _rotl32((keys * P32[2] + (seed + P32[4] + 4)) & M32, 17) * P32[3] & M32
    state = (state ^ (state >> 15)) * P32[1] & M32
    state = (state ^ (state >> 13)) * P32[2] & M32
    return state ^ (state >> 16)


def _both_seeds(keys: torch.Tensor, seed: int) -> torch.Tensor:
    hashes = [hashed(keys, by) for by in (0, seed) for hashed in (_murmur3_32, _xxh32)]
    return torch.stack(hashes, dim=1)


def _as_words(block: torch.Tensor, size: int) -> torch.Tensor:
    if size == 1:
        return block.long()
    kind = torch.int64 if size == 8 else torch.int32
    words = block.contiguous().reshape(-1).view(kind).reshape(len(block), block.shape[1] // size)
    return words if size == 8 else words.long() & M32


_XXH64 = XXH64(S64, _rotl64, _shr64, _as_words)


def _xxh64(x: torch.Tensor, seed: int) -> torch.Tensor:
    return _XXH64.key(x, torch.full((len(x),), seed, device=x.device, dtype=torch.int64))


def _xxh64_rows(x: torch.Tensor, seed: int) -> torch.Tensor:
    return _XXH64.rows(x, torch.full((len(x),), seed, device=x.device, dtype=torch.int64))


@torch.compiler.disable
@cache
def _positions(length: int, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(crc_positions(length).astype(np.int64), device=device)


def _crc32_blocks(blocks: torch.Tensor, seed: int) -> torch.Tensor:
    """The CRC-32 of each block: its bytes' contributions gathered a chunk at a time and folded by XOR."""
    length = blocks.shape[1]
    positions = _positions(length, blocks.device)
    crc = torch.zeros(blocks.shape[0], dtype=torch.int64, device=blocks.device)
    for start in range(0, length, CHUNK):
        stop = min(start + CHUNK, length)
        part = positions[torch.arange(start, stop, device=blocks.device), blocks[:, start:stop].long()]
        crc = xor_columns(crc, part)
    return crc ^ zlib.crc32(bytes(length), seed)


def _column(like: torch.Tensor, value: int) -> torch.Tensor:
    return torch.full((len(like),), value, dtype=torch.int64, device=like.device)


def _message(rows: torch.Tensor, tail: bytes) -> torch.Tensor:
    tail_bytes = torch.tensor(list(tail), dtype=torch.uint8, device=rows.device)
    return torch.cat([rows, tail_bytes.expand(len(rows), -1)], dim=1).long()


_DIGESTS = Digests(_column, partial(torch.stack, dim=1), _message)


def _md5_rows(rows: torch.Tensor, _: int) -> torch.Tensor:
    return _DIGESTS.md5(rows)


def _sha256_rows(rows: torch.Tensor, _: int) -> torch.Tensor:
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


def _held(x: np.ndarray, name: str) -> torch.Tensor:
    """The input on the device: 32-bit keys widened to int64, 64-bit keys as int64 bits, bytes as uint8."""
    match x.dtype:
        case np.uint32:
            return torch.as_tensor(x.astype(np.int64), device=name)
        case np.uint64:
            return torch.as_tensor(x.view(np.int64), device=name)
    return torch.as_tensor(x, device=name)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    hashes = bench(HASHES[data.params["hash"]])(_held(x, name), data.params["seed"]).cpu().numpy()
    wide = data.params["hash"] in ("xxh64", "xxh64_rows")
    data.check((hashes.view(np.uint32).reshape(len(x), 2) if wide else hashes).astype(np.float64))
