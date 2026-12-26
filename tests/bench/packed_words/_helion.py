"""The lanes of packed words in Helion, unpacked and repacked by PTX's own instructions through
`hl.inline_asm_elementwise`, in 512-word tiles, the 1-D elementwise form of upstream examples/add.py (revision v1.6.0).

Quads: `bfe.u32` and `bfe.s32` extract lane k (bits 8k to 8k + 7) zero- or sign-extended, and three `prmt.b32` byte
permutes pack the four lanes back. Pairs: `mov.b32 {lo, hi}, word` splits a word into its two int16 lanes and `mov.b32
word, {lo, hi}` packs them back; the unsigned reading masks each widened lane, since Helion lowers no uint16 lane.
Floats: Helion has no f16x2 type, so the copy of the word's two 16-bit float lanes stands in for the packed word."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.packed_words.common import words_of

UNSIGNED = "bfe.u32 $0, $4, 0, 8; bfe.u32 $1, $4, 8, 8; bfe.u32 $2, $4, 16, 8; bfe.u32 $3, $4, 24, 8;"
SIGNED = "bfe.s32 $0, $4, 0, 8; bfe.s32 $1, $4, 8, 8; bfe.s32 $2, $4, 16, 8; bfe.s32 $3, $4, 24, 8;"
PACK = "{ .reg .b32 lo, hi; prmt.b32 lo, $1, $2, 0x0040; prmt.b32 hi, $3, $4, 0x0040; prmt.b32 $0, lo, hi, 0x5410; }"


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def unpack_quads(words: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([words.size(0), 10], dtype=torch.int64, device=words.device)
    for tile in hl.tile(words.size(0)):
        word = words[tile]
        u0, u1, u2, u3 = hl.inline_asm_elementwise(
            UNSIGNED, "=r,=r,=r,=r,r", [word], (torch.int32, torch.int32, torch.int32, torch.int32), True, 1
        )
        s0, s1, s2, s3 = hl.inline_asm_elementwise(
            SIGNED, "=r,=r,=r,=r,r", [word], (torch.int32, torch.int32, torch.int32, torch.int32), True, 1
        )
        unsigned_word = hl.inline_asm_elementwise(PACK, "=r,r,r,r,r", [u0, u1, u2, u3], torch.int32, True, 1)
        signed_word = hl.inline_asm_elementwise(PACK, "=r,r,r,r,r", [s0, s1, s2, s3], torch.int32, True, 1)
        out[tile, 0] = u0.to(torch.int64)
        out[tile, 1] = u1.to(torch.int64)
        out[tile, 2] = u2.to(torch.int64)
        out[tile, 3] = u3.to(torch.int64)
        out[tile, 4] = unsigned_word.to(torch.int64) & 0xFFFFFFFF
        out[tile, 5] = s0.to(torch.int64)
        out[tile, 6] = s1.to(torch.int64)
        out[tile, 7] = s2.to(torch.int64)
        out[tile, 8] = s3.to(torch.int64)
        out[tile, 9] = signed_word.to(torch.int64) & 0xFFFFFFFF
    return out


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def unpack_pairs(words: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty([words.size(0), 6], dtype=torch.int64, device=words.device)
    for tile in hl.tile(words.size(0)):
        s0, s1 = hl.inline_asm_elementwise(
            "mov.b32 {$0, $1}, $2;", "=h,=h,r", [words[tile]], (torch.int16, torch.int16), True, 1
        )
        word = hl.inline_asm_elementwise("mov.b32 $0, {$1, $2};", "=r,h,h", [s0, s1], torch.int32, True, 1)
        word = word.to(torch.int64) & 0xFFFFFFFF
        out[tile, 0] = s0.to(torch.int64) & 0xFFFF
        out[tile, 1] = s1.to(torch.int64) & 0xFFFF
        out[tile, 2] = word
        out[tile, 3] = s0.to(torch.int64)
        out[tile, 4] = s1.to(torch.int64)
        out[tile, 5] = word
    return out


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def copy_lanes(half: torch.Tensor, brain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    half_out, brain_out = torch.empty_like(half), torch.empty_like(brain)
    for tile in hl.tile(half.size(0)):
        half_out[tile] = half[tile]
        brain_out[tile] = brain[tile]
    return half_out, brain_out


def copy_words(words: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return copy_lanes(words.view(torch.float16), words.view(torch.bfloat16))


UNPACKS = {"quads": unpack_quads, "pairs": unpack_pairs}


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,), kind = data.inputs, data.params["kind"]
    words = hold(words_of(codes, kind).view(np.int32), "cuda")
    if kind == "floats":
        copies = bench(copy_words)(words)
        data.check(np.stack([to_numpy(copy).view(np.uint32) for copy in copies], axis=1).astype(np.float64))
    else:
        data.check(to_numpy(bench(UNPACKS[kind])(words)))
