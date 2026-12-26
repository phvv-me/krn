"""Hashing in Helion, for the 16-bit keys at two seeds: murmur3_32 and xxh32 of each key at seed 0 and at the seed
0x9E3779B1, the published steps of common.py in torch ops over 1024-key tiles, the 1-D tile loop of examples/add.py
(revision v1.6.0). Each word is held in int64 below 2^32 and every product is masked back to 32 bits, as the torch
version does: a product that wraps int64 keeps its low 32 bits. A fixed Config, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

M32 = 0xFFFFFFFF
C1, C2 = 0xCC9E2D51, 0x1B873593
P1, P2, P3, P4, P5 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4))
def hashes(keys: torch.Tensor) -> torch.Tensor:
    out = torch.empty([keys.size(0), 4], dtype=torch.int64, device=keys.device)
    for tile in hl.tile(keys.size(0)):
        key = keys[tile]
        for column in hl.static_range(2):
            seed = column * P1
            k = key * C1 & M32
            k = ((k << 15) | (k >> 17)) & M32
            k = k * C2 & M32
            h = k ^ seed
            h = ((h << 13) | (h >> 19)) & M32
            h = (h * 5 + 0xE6546B64) & M32
            h = h ^ 4
            h = h ^ (h >> 16)
            h = h * 0x85EBCA6B & M32
            h = h ^ (h >> 13)
            h = h * 0xC2B2AE35 & M32
            out[tile, 2 * column] = h ^ (h >> 16)
            x = (key * P3 + (seed + P5 + 4)) & M32
            x = ((x << 17) | (x >> 15)) & M32
            x = x * P4 & M32
            x = x ^ (x >> 15)
            x = x * P2 & M32
            x = x ^ (x >> 13)
            x = x * P3 & M32
            out[tile, 2 * column + 1] = x ^ (x >> 16)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (keys,) = data.inputs
    data.check(to_numpy(bench(hashes)(hold(keys.astype(np.int64), "cuda"))).astype(np.float64))
