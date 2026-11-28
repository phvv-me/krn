"""Correctness folder F7 (packed float words) in Triton: each 32-bit word of common.py copied through float16 and
through bfloat16 pointers, two lanes a word; Triton has no f16x2 type, so a load and store of the word's two 16-bit
float lanes stands in for the packed word. One lane per thread and 1024 lanes per program, the elementwise kernel of
the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0)."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def copy_kernel(half_out, brain_out, half_ptr, brain_ptr, n_lanes, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_lanes
    tl.store(half_out + offsets, tl.load(half_ptr + offsets, mask=mask), mask=mask)
    tl.store(brain_out + offsets, tl.load(brain_ptr + offsets, mask=mask), mask=mask)


def copy_words(words: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    half, brain = words.view(torch.float16), words.view(torch.bfloat16)
    half_out, brain_out = torch.empty_like(half), torch.empty_like(brain)
    copy_kernel[(triton.cdiv(half.numel(), BLOCK),)](half_out, brain_out, half, brain, half.numel(), BLOCK=BLOCK)
    return half_out, brain_out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = hold((codes.astype(np.uint32) | (partners << 16)).view(np.int32), "cuda")
    copies = bench(copy_words)(words)
    data.check(np.stack([to_numpy(copy).view(np.uint32) for copy in copies], axis=1).astype(np.float64))
