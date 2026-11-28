"""Correctness folder H1 in eager PyTorch: murmur3_32 and xxh32 of each key at seed 0 and at the seed 0x9E3779B1, the
published steps of common.py on whole int64 tensors, on CUDA or MPS. torch has no hash call and its uint32 tensors
lack multiplication, so each word is held in int64 below 2^32 and every product is masked back to 32 bits: a product
that wraps int64 keeps its low 32 bits."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

M32 = 0xFFFFFFFF
C1, C2 = 0xCC9E2D51, 0x1B873593
P1, P2, P3, P4, P5 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1


def rotl(value: torch.Tensor, shift: int) -> torch.Tensor:
    return ((value << shift) | (value >> (32 - shift))) & M32


def murmur3_32(k: torch.Tensor, seed: int) -> torch.Tensor:
    k = rotl(k * C1 & M32, 15) * C2 & M32
    h = (rotl(k ^ seed, 13) * 5 + 0xE6546B64) & M32
    h = h ^ 4
    h = h ^ (h >> 16)
    h = h * 0x85EBCA6B & M32
    h = h ^ (h >> 13)
    h = h * 0xC2B2AE35 & M32
    return h ^ (h >> 16)


def xxh32(k: torch.Tensor, seed: int) -> torch.Tensor:
    h = rotl((k * P3 + (seed + P5 + 4)) & M32, 17) * P4 & M32
    h = h ^ (h >> 15)
    h = h * P2 & M32
    h = h ^ (h >> 13)
    h = h * P3 & M32
    return h ^ (h >> 16)


def hashes(keys: torch.Tensor) -> torch.Tensor:
    return torch.stack([murmur3_32(keys, 0), xxh32(keys, 0), murmur3_32(keys, P1), xxh32(keys, P1)], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (keys,) = data.inputs
    data.check(bench(hashes)(torch.as_tensor(keys.astype(np.int64), device=name)).cpu().numpy().astype(np.float64))
