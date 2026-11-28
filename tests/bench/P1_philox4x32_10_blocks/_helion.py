"""Correctness folder P1 in Helion: Philox-4x32-10 of each counter block, the ten rounds of common.py in torch ops over
1024-block tiles, the 1-D tile loop of examples/add.py (revision v1.6.0). Helion's hl.rand and hl.randint
(helion/language/random_ops.py) draw from a seed and the tile's offsets, not a caller's counter and key words, so the
rounds are written out as the torch version writes them: each word in int64 below 2^32, the high word of a product
(p >> 32) & M32. The counters and keys are the folder's affine maps of the patterns, built on the host as the krn
version builds them. A fixed Config, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

MASK = 0xFFFFFFFF
M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85
MAPS = ((0x9E3779B9, 0x243F6A88), (0x85EBCA6B, 0x13198A2E), (0xC2B2AE35, 0x03707344), (0x27D4EB2F, 0x165667B1))


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4))
def philox(words: torch.Tensor) -> torch.Tensor:
    n = words.size(1)
    out = torch.empty([n, 4], dtype=torch.int64, device=words.device)
    for tile in hl.tile(n):
        c0, c1, c2, c3 = words[0, tile], words[1, tile], words[2, tile], words[3, tile]
        k0, k1 = words[4, tile], words[5, tile]
        for _ in hl.static_range(10):
            product0, product1 = c0 * M0, c2 * M1
            c0, c1, c2, c3 = (
                (product1 >> 32) & MASK ^ c1 ^ k0,
                product1 & MASK,
                (product0 >> 32) & MASK ^ c3 ^ k1,
                product0 & MASK,
            )
            k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
        out[tile, 0] = c0
        out[tile, 1] = c1
        out[tile, 2] = c2
        out[tile, 3] = c3
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    k = codes.astype(np.uint32)
    counter = [k * np.uint32(a) + np.uint32(b) for a, b in MAPS]
    key = [(k ^ np.uint32(0xA4093822)) * np.uint32(0x9E3779B1), (k + np.uint32(0x299F31D0)) * np.uint32(0x85EBCA77)]
    words = hold(np.stack([*counter, *key]).astype(np.int64), "cuda")
    data.check(to_numpy(bench(philox)(words)).astype(np.float64))
