"""Feature folder H1 in MLX: MurmurHash3 x86_32 and xxHash32 of one 4-byte key, seeds 0 and P1, by the published steps
of common.py on int64 arrays: each word is held below 2^32 and every product is masked back to 32 bits, as the torch
version does."""

import mlx.core as mx
import numpy as np
from kbench import setup

M32 = 0xFFFFFFFF
C1, C2 = 0xCC9E2D51, 0x1B873593
P1, P2, P3, P4, P5 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1


def _rotl(value: mx.array, shift: int) -> mx.array:
    return ((value << shift) | (value >> (32 - shift))) & M32


def _murmur3_32(k: mx.array, seed: int) -> mx.array:
    k = _rotl(k * C1 & M32, 15) * C2 & M32
    h = (_rotl(k ^ seed, 13) * 5 + 0xE6546B64) & M32
    h = h ^ 4
    h = h ^ (h >> 16)
    h = h * 0x85EBCA6B & M32
    h = h ^ (h >> 13)
    h = h * 0xC2B2AE35 & M32
    return h ^ (h >> 16)


def _xxh32(k: mx.array, seed: int) -> mx.array:
    h = _rotl((k * P3 + (seed + P5 + 4)) & M32, 17) * P4 & M32
    h = h ^ (h >> 15)
    h = h * P2 & M32
    h = h ^ (h >> 13)
    h = h * P3 & M32
    return h ^ (h >> 16)


@mx.compile
def _hashes(keys: mx.array) -> mx.array:
    return mx.stack([_murmur3_32(keys, 0), _xxh32(keys, 0), _murmur3_32(keys, P1), _xxh32(keys, P1)], axis=1)


def hashes(keys: mx.array) -> mx.array:
    out = _hashes(keys)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (keys,) = data.inputs
    data.check(np.array(bench(hashes)(mx.array(keys.astype(np.int64)))).astype(np.float64))
