"""Correctness folder H1 in Triton: murmur3_32 and xxh32 of each key at seed 0 and at the seed 0x9E3779B1, the
published steps of common.py on uint32 lanes, whose products wrap to 32 bits and whose right shifts are logical. One
key per lane and 1024 lanes per program, the flat grid of the vector-add tutorial (python/tutorials/01-vector-add.py,
revision v3.9.0); each lane writes its key's four words."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def rotl(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def murmur3_32(k, seed):
    k = rotl(k * 0xCC9E2D51, 15) * 0x1B873593
    h = rotl(seed ^ k, 13) * 5 + 0xE6546B64
    h ^= 4
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def xxh32(k, seed):
    h = rotl(seed + 0x165667B1 + 4 + k * 0xC2B2AE3D, 17) * 0x27D4EB2F
    h ^= h >> 15
    h *= 0x85EBCA77
    h ^= h >> 13
    h *= 0xC2B2AE3D
    return h ^ (h >> 16)


@triton.jit
def hash_kernel(out_ptr, keys_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    k = tl.load(keys_ptr + offsets, mask=mask)
    zero = tl.zeros([BLOCK], tl.uint32)
    golden = tl.full([BLOCK], 0x9E3779B1, tl.uint32)
    row = out_ptr + offsets * 4
    tl.store(row, murmur3_32(k, zero), mask=mask)
    tl.store(row + 1, xxh32(k, zero), mask=mask)
    tl.store(row + 2, murmur3_32(k, golden), mask=mask)
    tl.store(row + 3, xxh32(k, golden), mask=mask)


def hashes(keys: torch.Tensor) -> torch.Tensor:
    n = keys.numel()
    out = torch.empty((n, 4), dtype=torch.uint32, device=keys.device)
    hash_kernel[(triton.cdiv(n, BLOCK),)](out, keys, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (keys,) = data.inputs
    data.check(to_numpy(bench(hashes)(hold(keys, "cuda"))).astype(np.float64))
