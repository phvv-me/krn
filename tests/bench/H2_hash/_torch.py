"""Hashing at scale in eager PyTorch, on CUDA or MPS. torch has no hash call and its unsigned tensors lack
multiplication, so a 32-bit word is held in int64 below 2^32 with every product masked back, and a 64-bit word is the
int64 of the same bits, whose products wrap alike and whose right shifts are masked to be logical. The CRC is affine
over GF(2): each block's is the XOR of what its bytes add, gathered from a table of every position, and the CRC of as
many zero bytes. MD5 and SHA-256 pad every row alike, then run their rounds on one column of words for all rows at
once, with their constants computed from their definitions."""

import math
import zlib
from functools import cache

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

from tests.bench.H2_hash.arrays import XXH64, crc_positions, xor_columns
from tests.bench.H2_hash.common import PRIME32, PRIME64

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


# A constant, so torch.compile calls it rather than tracing it: Dynamo ignores `cache` and would turn its NumPy uint32
# shifts into torch ones, which torch lacks (GH200, 2026-12-04)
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


@cache
def _tables() -> tuple[list[int], list[int], list[int], tuple[int, ...], tuple[int, ...]]:
    """SHA-256's round constants and start, and MD5's round constants, shifts and start.

    SHA-256's are the first 32 bits of the fractional parts of the cube and square roots of the first primes."""

    def root_bits(prime: int, degree: int) -> int:
        scaled, low, high = prime << (degree * 32), 0, 1 << 40
        while low < high:
            mid = (low + high + 1) // 2
            low, high = (mid, high) if mid**degree <= scaled else (low, mid - 1)
        return low & M32

    primes = [p for p in range(2, 312) if all(p % q for q in range(2, p))]
    sha256_k, sha256_iv = [root_bits(p, 3) for p in primes[:64]], [root_bits(p, 2) for p in primes[:8]]
    md5_k = [int(abs(math.sin(i + 1)) * 2**32) & M32 for i in range(64)]
    md5_shifts = (7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21)  # four a round, each round's own four
    return sha256_k, sha256_iv, md5_k, md5_shifts, (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)


def _words(rows: torch.Tensor, *, big: bool) -> torch.Tensor:
    """The 32-bit words of each row padded as MD5 and SHA pad, shape (rows, words).

    The row, 0x80, zeros, and the bit length in the last eight bytes, big-endian for SHA and little-endian for MD5."""
    width = rows.shape[1]
    total = (width + 8 + 64) // 64 * 64
    length = (8 * width).to_bytes(8, "big" if big else "little")
    tail = torch.tensor([0x80, *bytes(total - width - 9), *length], dtype=torch.uint8, device=rows.device)
    message = torch.cat([rows, tail.expand(rows.shape[0], -1)], dim=1).long().view(rows.shape[0], total // 4, 4)
    order = (24, 16, 8, 0) if big else (0, 8, 16, 24)
    words = message[:, :, 0] << order[0]
    for k in (1, 2, 3):
        words = words | (message[:, :, k] << order[k])
    return words


def _sha256_rows(rows: torch.Tensor, _: int) -> torch.Tensor:
    """SHA-256 of each row as its eight big-endian words, shape (rows, 8), a block at a time."""

    def _rotr32(value: torch.Tensor, shift: int) -> torch.Tensor:
        return ((value >> shift) | (value << (32 - shift))) & M32

    words, (constants, start) = _words(rows, big=True), _tables()[:2]
    state = [torch.full((rows.shape[0],), v, dtype=torch.int64, device=rows.device) for v in start]
    for block in range(0, words.shape[1], 16):
        schedule = [words[:, block + t] for t in range(16)]
        for t in range(16, 64):
            low, high = schedule[t - 15], schedule[t - 2]
            spread0 = _rotr32(low, 7) ^ _rotr32(low, 18) ^ (low >> 3)
            spread1 = _rotr32(high, 17) ^ _rotr32(high, 19) ^ (high >> 10)
            schedule.append((spread1 + schedule[t - 7] + spread0 + schedule[t - 16]) & M32)
        a, b, c, d, e, f, g, h = state
        for t in range(64):
            first = (
                h
                + (_rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25))
                + ((e & f) ^ (~e & g))
                + constants[t]
                + schedule[t]
            )
            second = (_rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))
            a, b, c, d, e, f, g, h = (first + second) & M32, a, b, c, (d + first) & M32, e, f, g
        state = [(old + new) & M32 for old, new in zip(state, (a, b, c, d, e, f, g, h), strict=True)]
    return torch.stack(state, dim=1)


def _md5_rows(rows: torch.Tensor, _: int) -> torch.Tensor:
    """MD5 of each row as its four little-endian words, shape (rows, 4), a block at a time."""
    words, (constants, shifts, start) = _words(rows, big=False), _tables()[2:]
    state = [torch.full((rows.shape[0],), v, dtype=torch.int64, device=rows.device) for v in start]
    for block in range(0, words.shape[1], 16):
        a, b, c, d = state
        for i in range(64):
            mixed = ((b & c) | (~b & d), (d & b) | (~d & c), b ^ c ^ d, c ^ ((b | ~d) & M32))[i // 16]
            read = (i, 5 * i + 1, 3 * i + 5, 7 * i)[i // 16] % 16
            total = (a + mixed + constants[i] + words[:, block + read]) & M32
            shift = shifts[i // 16 * 4 + i % 4]
            a, b, c, d = d, (b + (((total << shift) | (total >> (32 - shift))) & M32)) & M32, b, c
        state = [(old + new) & M32 for old, new in zip(state, (a, b, c, d), strict=True)]
    return torch.stack(state, dim=1)


HASHES = {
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
