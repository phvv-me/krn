"""Correctness folder P1 in Triton: Philox-4x32-10 of each counter block with tl.philox_impl, the rounds under
tl.randint4x (python/triton/language/random.py, revision v3.9.0), which takes the caller's four counter words and two
key words; tl.randint4x itself fixes counter words two and three at zero and one key for the launch, so it cannot reach
the folder's blocks. One block per lane and 1024 lanes per program, the flat grid of the vector-add tutorial
(python/tutorials/01-vector-add.py); the counters and keys are the folder's affine maps of the patterns, built on the
host as the krn version builds them."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024
MAPS = ((0x9E3779B9, 0x243F6A88), (0x85EBCA6B, 0x13198A2E), (0xC2B2AE35, 0x03707344), (0x27D4EB2F, 0x165667B1))


@triton.jit
def philox_kernel(out_ptr, c0_ptr, c1_ptr, c2_ptr, c3_ptr, k0_ptr, k1_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    words = tl.philox_impl(
        tl.load(c0_ptr + offsets, mask=mask),
        tl.load(c1_ptr + offsets, mask=mask),
        tl.load(c2_ptr + offsets, mask=mask),
        tl.load(c3_ptr + offsets, mask=mask),
        tl.load(k0_ptr + offsets, mask=mask),
        tl.load(k1_ptr + offsets, mask=mask),
        10,
    )
    row = out_ptr + offsets * 4
    for word in tl.static_range(4):
        tl.store(row + word, words[word], mask=mask)


def philox(*words: torch.Tensor) -> torch.Tensor:
    n = words[0].numel()
    out = torch.empty((n, 4), dtype=torch.uint32, device=words[0].device)
    philox_kernel[(triton.cdiv(n, BLOCK),)](out, *words, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    k = codes.astype(np.uint32)
    counter = [k * np.uint32(a) + np.uint32(b) for a, b in MAPS]
    key = [(k ^ np.uint32(0xA4093822)) * np.uint32(0x9E3779B1), (k + np.uint32(0x299F31D0)) * np.uint32(0x85EBCA77)]
    words = [hold(word, "cuda") for word in (*counter, *key)]
    data.check(to_numpy(bench(philox)(*words)).astype(np.float64))
