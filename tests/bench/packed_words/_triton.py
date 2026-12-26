"""The lanes of packed words in Triton, unpacked and repacked by PTX's own instructions through
`tl.inline_asm_elementwise`, one word per lane and 1024 lanes per program, the elementwise kernel of the Triton
vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0).

Quads: `bfe.u32` and `bfe.s32` extract lane k (bits 8k to 8k + 7) zero- or sign-extended, and three `prmt.b32` byte
permutes pack the four lanes back. Pairs: `mov.b32 {lo, hi}, word` splits a word into its two 16-bit lanes, read as
uint16 or as int16 by the lane type, and `mov.b32 word, {lo, hi}` packs them back. Floats: Triton has no f16x2 type, so
a load and store of the word's two 16-bit float lanes stands in for the packed word."""

from functools import partial

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.packed_words.common import words_of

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
def quads_kernel(out_ptr, words_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    word = tl.load(words_ptr + offsets, mask=mask)
    row = out_ptr + offsets * 10
    _store_quad(row, word, UNSIGNED, mask)
    _store_quad(row + 5, word, SIGNED, mask)


@triton.jit
def _pack(low, high):
    word = tl.inline_asm_elementwise("mov.b32 $0, {$1, $2};", "=r,h,h", [low, high], tl.uint32, True, 1)
    return word.to(tl.int64)


@triton.jit
def pairs_kernel(out_ptr, words_ptr, n_elements, BLOCK: tl.constexpr):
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


def unpack(kernel, columns: int, words: torch.Tensor) -> torch.Tensor:
    n = words.numel()
    out = torch.empty((n, columns), dtype=torch.int64, device=words.device)
    kernel[(triton.cdiv(n, BLOCK),)](out, words, n, BLOCK=BLOCK)
    return out


UNPACKS = {"quads": partial(unpack, quads_kernel, 10), "pairs": partial(unpack, pairs_kernel, 6)}


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    (codes,), kind = data.inputs, data.params["kind"]
    words = hold(words_of(codes, kind).view(np.int32), "cuda")
    if kind == "floats":
        copies = bench(copy_words)(words)
        data.check(np.stack([to_numpy(copy).view(np.uint32) for copy in copies], axis=1).astype(np.float64))
    else:
        data.check(to_numpy(bench(UNPACKS[kind])(words)))
