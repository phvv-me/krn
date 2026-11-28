"""Correctness folder F7 (packed pairs) in Triton: the two 16-bit lanes of each word of common.py, lane 0 lowest,
unpacked and repacked by PTX's own packed move through `tl.inline_asm_elementwise`: `mov.b32 {lo, hi}, word` splits a
word into its two 16-bit lanes, read as uint16 or as int16 by the lane type, and `mov.b32 word, {lo, hi}` packs them
back. One word per lane and 1024 lanes per program, the elementwise kernel of the Triton vector-add tutorial
(python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of six int64 columns."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024


@triton.jit
def _pack(low, high):
    word = tl.inline_asm_elementwise("mov.b32 $0, {$1, $2};", "=r,h,h", [low, high], tl.uint32, True, 1)
    return word.to(tl.int64)


@triton.jit
def unpack_kernel(out_ptr, words_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    word = tl.load(words_ptr + offsets, mask=mask)
    u0, u1 = tl.inline_asm_elementwise("mov.b32 {$0, $1}, $2;", "=h,=h,r", [word], (tl.uint16, tl.uint16), True, 1)
    s0, s1 = tl.inline_asm_elementwise("mov.b32 {$0, $1}, $2;", "=h,=h,r", [word], (tl.int16, tl.int16), True, 1)
    row = out_ptr + offsets * 6
    tl.store(row, u0.to(tl.int64), mask=mask)
    tl.store(row + 1, u1.to(tl.int64), mask=mask)
    tl.store(row + 2, _pack(u0, u1), mask=mask)
    tl.store(row + 3, s0.to(tl.int64), mask=mask)
    tl.store(row + 4, s1.to(tl.int64), mask=mask)
    tl.store(row + 5, _pack(s0, s1), mask=mask)


def unpack(words: torch.Tensor) -> torch.Tensor:
    n = words.numel()
    out = torch.empty((n, 6), dtype=torch.int64, device=words.device)
    unpack_kernel[(triton.cdiv(n, BLOCK),)](out, words, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = hold((codes.astype(np.uint32) | (partners << 16)).view(np.int32), "cuda")
    data.check(to_numpy(bench(unpack)(words)))
