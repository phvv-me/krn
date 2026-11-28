"""Correctness folder F7 (packed quads) in Helion: the four 8-bit lanes of each word of common.py, lane 0 lowest,
unpacked and repacked by PTX's own byte instructions through `hl.inline_asm_elementwise`: `bfe.u32` and `bfe.s32`
extract lane k (bits 8k to 8k + 7) zero- or sign-extended, and three `prmt.b32` byte permutes pack the four lanes back
into the word. 512-word tiles, the 1-D elementwise form of upstream examples/add.py (revision v1.6.0), each tile
writing its rows of ten int64 columns."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy

UNSIGNED = "bfe.u32 $0, $4, 0, 8; bfe.u32 $1, $4, 8, 8; bfe.u32 $2, $4, 16, 8; bfe.u32 $3, $4, 24, 8;"
SIGNED = "bfe.s32 $0, $4, 0, 8; bfe.s32 $1, $4, 8, 8; bfe.s32 $2, $4, 16, 8; bfe.s32 $3, $4, 24, 8;"
PACK = "{ .reg .b32 lo, hi; prmt.b32 lo, $1, $2, 0x0040; prmt.b32 hi, $3, $4, 0x0040; prmt.b32 $0, lo, hi, 0x5410; }"


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def unpack(words: torch.Tensor) -> torch.Tensor:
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


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    words = hold((codes.astype(np.uint32) | ((codes ^ 0xFFFF).astype(np.uint32) << 16)).view(np.int32), "cuda")
    data.check(to_numpy(bench(unpack)(words)))
