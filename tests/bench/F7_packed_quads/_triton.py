"""Correctness folder F7 (packed quads) in Triton: the four 8-bit lanes of each word of common.py, lane 0 lowest,
unpacked and repacked by PTX's own byte instructions through `tl.inline_asm_elementwise`: `bfe.u32` and `bfe.s32`
extract lane k (bits 8k to 8k + 7) zero- or sign-extended, and three `prmt.b32` byte permutes pack the four lanes back
into the word. One word per lane and 1024 lanes per program, the elementwise kernel of the Triton vector-add tutorial
(python/tutorials/01-vector-add.py, revision v3.9.0); each lane writes its row of ten int64 columns."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

BLOCK = 1024
UNSIGNED = tl.constexpr("bfe.u32 $0, $4, 0, 8; bfe.u32 $1, $4, 8, 8; bfe.u32 $2, $4, 16, 8; bfe.u32 $3, $4, 24, 8;")
SIGNED = tl.constexpr("bfe.s32 $0, $4, 0, 8; bfe.s32 $1, $4, 8, 8; bfe.s32 $2, $4, 16, 8; bfe.s32 $3, $4, 24, 8;")
PACK = tl.constexpr(
    "{ .reg .b32 lo, hi; prmt.b32 lo, $1, $2, 0x0040; prmt.b32 hi, $3, $4, 0x0040; prmt.b32 $0, lo, hi, 0x5410; }"
)


@triton.jit
def _store_quad(row, word, ASM: tl.constexpr, mask):
    """Store the four lanes of `word` that `ASM` extracts, then the word they pack back into."""
    lanes = tl.inline_asm_elementwise(ASM, "=r,=r,=r,=r,r", [word], (tl.int32, tl.int32, tl.int32, tl.int32), True, 1)
    for k in tl.static_range(4):
        tl.store(row + k, lanes[k].to(tl.int64), mask=mask)
    repacked = tl.inline_asm_elementwise(
        PACK, "=r,r,r,r,r", [lanes[0], lanes[1], lanes[2], lanes[3]], tl.uint32, True, 1
    )
    tl.store(row + 4, repacked.to(tl.int64), mask=mask)


@triton.jit
def unpack_kernel(out_ptr, words_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    word = tl.load(words_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 10
    _store_quad(row, word, UNSIGNED, mask)
    _store_quad(row + 5, word, SIGNED, mask)


def unpack(words: torch.Tensor) -> torch.Tensor:
    n = words.numel()
    out = torch.empty((n, 10), dtype=torch.int64, device=words.device)
    unpack_kernel[(triton.cdiv(n, BLOCK),)](out, words, n, BLOCK=BLOCK)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,) = data.inputs
    words = hold((codes.astype(np.uint32) | ((codes ^ 0xFFFF).astype(np.uint32) << 16)).view(np.int32), "cuda")
    data.check(to_numpy(bench(unpack)(words)))
