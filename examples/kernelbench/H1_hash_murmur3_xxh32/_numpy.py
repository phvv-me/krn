"""Correctness folder H1 in NumPy: murmur3_32 and xxh32 of each key at seed 0 and at the seed 0x9E3779B1, the published
steps on whole uint32 vectors, which wrap to 32 bits, checked on every row against the references of common.py."""

import numpy as np
from kbench import setup

C1, C2 = np.uint32(0xCC9E2D51), np.uint32(0x1B873593)
P2, P3, P4, P5 = np.uint32(0x85EBCA77), np.uint32(0xC2B2AE3D), np.uint32(0x27D4EB2F), np.uint32(0x165667B1)
PRIME32_1 = 0x9E3779B1


def rotl(value: np.ndarray, shift: int) -> np.ndarray:
    return (value << np.uint32(shift)) | (value >> np.uint32(32 - shift))


def murmur3_32(keys: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    k = rotl(keys * C1, 15) * C2
    h = rotl(seeds ^ k, 13) * np.uint32(5) + np.uint32(0xE6546B64)
    h ^= np.uint32(4)
    h ^= h >> np.uint32(16)
    h = h * np.uint32(0x85EBCA6B)
    h ^= h >> np.uint32(13)
    h = h * np.uint32(0xC2B2AE35)
    return h ^ (h >> np.uint32(16))


def xxh32(keys: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    h = seeds + P5 + np.uint32(4)
    h = rotl(h + keys * P3, 17) * P4
    h ^= h >> np.uint32(15)
    h = h * P2
    h ^= h >> np.uint32(13)
    h = h * P3
    return h ^ (h >> np.uint32(16))


@setup
def check(data):
    (keys,) = data.inputs
    columns = []
    for seed in (0, PRIME32_1):
        seeds = np.full(keys.shape, seed, np.uint32)
        columns += [murmur3_32(keys, seeds), xxh32(keys, seeds)]
    data.check(np.stack(columns, axis=1).astype(np.float64))
