"""Correctness folder P1 in eager PyTorch: Philox-4x32-10 of each counter block, the ten rounds of common.py on whole
int64 tensors, on CUDA or MPS. torch's own Philox (its CUDA generator) takes a seed and an offset, not a caller's four
counter words and two key words, so the rounds are written out: each word is held in int64 below 2^32, and the 64-bit
product keeps its bit pattern when it wraps int64, so its high word is (p >> 32) & M32 and its low word p & M32. The
counters and keys are the folder's affine maps of the patterns, built on the host as the krn version builds them."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

MASK = 0xFFFFFFFF
M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85
MAPS = ((0x9E3779B9, 0x243F6A88), (0x85EBCA6B, 0x13198A2E), (0xC2B2AE35, 0x03707344), (0x27D4EB2F, 0x165667B1))


def philox(*words: torch.Tensor) -> torch.Tensor:
    c0, c1, c2, c3, k0, k1 = words
    for round_index in range(10):
        if round_index:
            k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
        product0, product1 = c0 * M0, c2 * M1
        c0, c1, c2, c3 = (
            (product1 >> 32) & MASK ^ c1 ^ k0,
            product1 & MASK,
            (product0 >> 32) & MASK ^ c3 ^ k1,
            product0 & MASK,
        )
    return torch.stack([c0, c1, c2, c3], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    k = codes.astype(np.uint32)
    counter = [k * np.uint32(a) + np.uint32(b) for a, b in MAPS]
    key = [(k ^ np.uint32(0xA4093822)) * np.uint32(0x9E3779B1), (k + np.uint32(0x299F31D0)) * np.uint32(0x85EBCA77)]
    words = [torch.as_tensor(word.astype(np.int64), device=name) for word in (*counter, *key)]
    data.check(bench(philox)(*words).cpu().numpy().astype(np.float64))
