"""Correctness folder F7 (packed pairs) in Helion: the two 16-bit lanes of each word of common.py, lane 0 lowest,
unpacked and repacked by PTX's own packed move through `hl.inline_asm_elementwise`: `mov.b32 {lo, hi}, word` splits a
word into its two int16 lanes and `mov.b32 word, {lo, hi}` packs them back; the unsigned reading masks each widened
lane, since Helion lowers no uint16 lane. 512-word tiles, the 1-D elementwise form of upstream examples/add.py
(revision v1.6.0), each tile writing its rows of six int64 columns."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def unpack(words: torch.Tensor) -> torch.Tensor:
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


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = hold((codes.astype(np.uint32) | (partners << 16)).view(np.int32), "cuda")
    data.check(to_numpy(bench(unpack)(words)))
