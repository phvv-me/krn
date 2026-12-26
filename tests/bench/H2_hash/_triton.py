"""Hashing at scale in Triton: one key, row or block a lane and 1024 lanes a program, the flat grid of the vector-add
tutorial (python/tutorials/01-vector-add.py, revision v3.9.0). Lanes hold uint32 or uint64 words, whose products wrap
and whose right shifts are logical. A row's words are read byte by byte; a block's CRC runs through zlib's byte table,
a byte at a time."""

from functools import cache

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup

from tests.bench.H2_hash.arrays import crc_table

BLOCK = tl.constexpr(1024)


@triton.jit
def rotl(value, shift: tl.constexpr, bits: tl.constexpr):
    return (value << shift) | (value >> (bits - shift))


@triton.jit
def lanes():
    return tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)


@triton.jit
def murmur3_32(key, seed):
    scrambled = rotl(key * 0xCC9E2D51, 15, 32) * 0x1B873593
    state = (rotl(seed.to(tl.uint32) ^ scrambled, 13, 32) * 5 + 0xE6546B64) ^ 4
    state = (state ^ (state >> 16)) * 0x85EBCA6B
    state = (state ^ (state >> 13)) * 0xC2B2AE35
    return state ^ (state >> 16)


@triton.jit
def xxh32(key, seed):
    state = rotl(seed.to(tl.uint32) + 0x165667B1 + 4 + key * 0xC2B2AE3D, 17, 32) * 0x27D4EB2F
    state = (state ^ (state >> 15)) * 0x85EBCA77
    state = (state ^ (state >> 13)) * 0xC2B2AE3D
    return state ^ (state >> 16)


@triton.jit
def murmur3_kernel(out_ptr, keys_ptr, n, seed):
    offsets = lanes()
    mask = offsets < n
    tl.store(out_ptr + offsets, murmur3_32(tl.load(keys_ptr + offsets, mask=mask), seed), mask=mask)


@triton.jit
def xxh32_kernel(out_ptr, keys_ptr, n, seed):
    offsets = lanes()
    mask = offsets < n
    tl.store(out_ptr + offsets, xxh32(tl.load(keys_ptr + offsets, mask=mask), seed), mask=mask)


@triton.jit
def both_seeds_kernel(out_ptr, keys_ptr, n, seed):
    offsets = lanes()
    mask = offsets < n
    key = tl.load(keys_ptr + offsets, mask=mask)
    zero = tl.zeros_like(key)
    row = out_ptr + offsets * 4
    tl.store(row, murmur3_32(key, zero), mask=mask)
    tl.store(row + 1, xxh32(key, zero), mask=mask)
    tl.store(row + 2, murmur3_32(key, seed), mask=mask)
    tl.store(row + 3, xxh32(key, seed), mask=mask)


@triton.jit
def round64(acc, lane):
    return rotl(acc + lane * 0xC2B2AE3D27D4EB4F, 31, 64) * 0x9E3779B185EBCA87


@triton.jit
def merged64(state, lane):
    return (state ^ round64(tl.zeros_like(lane), lane)) * 0x9E3779B185EBCA87 + 0x85EBCA77C2B2AE63


@triton.jit
def word64(state, word):
    return rotl(state ^ round64(tl.zeros_like(word), word), 27, 64) * 0x9E3779B185EBCA87 + 0x85EBCA77C2B2AE63


@triton.jit
def avalanche64(state):
    state = (state ^ (state >> 33)) * 0xC2B2AE3D27D4EB4F
    state = (state ^ (state >> 29)) * 0x165667B19E3779F9
    return state ^ (state >> 32)


@triton.jit
def xxh64_kernel(out_ptr, keys_ptr, n, seed):
    offsets = lanes()
    mask = offsets < n
    key = tl.load(keys_ptr + offsets, mask=mask)
    start = tl.zeros_like(key) + seed.to(tl.uint64) + 0x27D4EB2F165667C5 + 8
    tl.store(out_ptr + offsets, avalanche64(word64(start, key)), mask=mask)


@triton.jit
def word_at(rows_ptr, base, mask, BYTES: tl.constexpr):
    """The little-endian word of BYTES bytes at `base` of each lane, read byte by byte."""
    word = tl.zeros(base.shape, tl.uint64)
    for j in tl.static_range(BYTES):
        word |= tl.load(rows_ptr + base + j, mask=mask).to(tl.uint64) << (8 * j)
    return word


@triton.jit
def stripe64(rows_ptr, base, mask, seed, STRIPES: tl.constexpr):
    start = tl.zeros(base.shape, tl.uint64) + seed.to(tl.uint64)
    lane1 = start + 0x9E3779B185EBCA87 + 0xC2B2AE3D27D4EB4F
    lane2 = start + 0xC2B2AE3D27D4EB4F
    lane3 = start
    lane4 = start - 0x9E3779B185EBCA87
    for stripe in range(STRIPES):
        pos = base + stripe * 32
        lane1 = round64(lane1, word_at(rows_ptr, pos, mask, 8))
        lane2 = round64(lane2, word_at(rows_ptr, pos + 8, mask, 8))
        lane3 = round64(lane3, word_at(rows_ptr, pos + 16, mask, 8))
        lane4 = round64(lane4, word_at(rows_ptr, pos + 24, mask, 8))
    state = rotl(lane1, 1, 64) + rotl(lane2, 7, 64) + rotl(lane3, 12, 64) + rotl(lane4, 18, 64)
    return merged64(merged64(merged64(merged64(state, lane1), lane2), lane3), lane4)


@triton.jit
def xxh64_rows_kernel(out_ptr, rows_ptr, n, seed, WIDTH: tl.constexpr):
    offsets = lanes()
    mask = offsets < n
    base = offsets * WIDTH
    if WIDTH >= 32:
        state = stripe64(rows_ptr, base, mask, seed, WIDTH // 32)
    else:
        state = tl.zeros(base.shape, tl.uint64) + seed.to(tl.uint64) + 0x27D4EB2F165667C5
    state += WIDTH
    for i in tl.static_range(WIDTH % 32 // 8):
        state = word64(state, word_at(rows_ptr, base + WIDTH // 32 * 32 + 8 * i, mask, 8))
    if WIDTH % 8 >= 4:
        state = rotl(state ^ (word_at(rows_ptr, base + WIDTH // 8 * 8, mask, 4) * 0x9E3779B185EBCA87), 23, 64)
        state = state * 0xC2B2AE3D27D4EB4F + 0x165667B19E3779F9
    for i in tl.static_range(WIDTH % 4):
        byte = word_at(rows_ptr, base + WIDTH // 4 * 4 + i, mask, 1)
        state = rotl(state ^ (byte * 0x27D4EB2F165667C5), 11, 64) * 0x9E3779B185EBCA87
    tl.store(out_ptr + offsets, avalanche64(state), mask=mask)


@triton.jit
def crc32_kernel(out_ptr, blocks_ptr, table_ptr, n, seed, WIDTH: tl.constexpr):
    offsets = lanes()
    mask = offsets < n
    base = offsets * WIDTH
    crc = tl.zeros([BLOCK], tl.uint32) + (seed.to(tl.uint32) ^ 0xFFFFFFFF)
    for j in range(WIDTH):
        byte = tl.load(blocks_ptr + base + j, mask=mask).to(tl.uint32)
        crc = tl.load(table_ptr + ((crc ^ byte) & 0xFF)) ^ (crc >> 8)
    tl.store(out_ptr + offsets, crc ^ 0xFFFFFFFF, mask=mask)


@cache
def _table(device: torch.device) -> torch.Tensor:
    """zlib's byte table of the reflected CRC-32, on the card."""
    return torch.as_tensor(crc_table(), device=device)


KERNELS = {
    "both_seeds": (both_seeds_kernel, torch.uint32),
    "murmur3_32": (murmur3_kernel, torch.uint32),
    "xxh32": (xxh32_kernel, torch.uint32),
    "xxh64": (xxh64_kernel, torch.uint64),
    "xxh64_rows": (xxh64_rows_kernel, torch.uint64),
    "crc32_blocks": (crc32_kernel, torch.uint32),
}


def _hashed(name: str, x: torch.Tensor, seed: int) -> torch.Tensor:
    n = x.shape[0]
    grid = (triton.cdiv(n, BLOCK.value),)
    kernel, word = KERNELS[name]
    out = torch.empty((n, 4) if name == "both_seeds" else n, dtype=word, device=x.device)
    if n:
        table = (_table(x.device),) if name == "crc32_blocks" else ()
        kernel[grid](out, x, *table, n, seed, *x.shape[1:])
    return out


@setup
def check(data, bench):
    if data.params["hash"] in ("md5_rows", "sha256_rows"):
        pytest.skip("unsupported: MD5 and SHA-256 are not written for this language yet")
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    hashes = bench(_hashed)(data.params["hash"], torch.as_tensor(x, device="cuda"), data.params["seed"]).cpu().numpy()
    wide = hashes.dtype == np.uint64
    data.check((hashes.view(np.uint32).reshape(len(x), 2) if wide else hashes).astype(np.float64))
