"""Correctness folder U1 in Helion: the first invalid byte, validity and code-point count of every two-byte row, in
torch ops over 1024-row tiles, the 1-D tile loop of examples/add.py (revision v1.6.0). Helion has no string decoder, so
the closed form of Unicode's well-formed byte table (The Unicode Standard 16.0, Table 3-7) stands in for
krn.data.strings, as in the torch version. A fixed Config, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1024], num_warps=4))
def utf8_rows(codes: torch.Tensor) -> torch.Tensor:
    out = torch.empty([codes.size(0), 3], dtype=torch.int64, device=codes.device)
    for tile in hl.tile(codes.size(0)):
        code = codes[tile]
        first, second = code >> 8, code & 0xFF
        ascii_first = (first < 0x80).to(torch.int64)
        lead_continuation = (first >= 0xC2) & (first <= 0xDF) & (second >= 0x80) & (second <= 0xBF)
        valid = ((first < 0x80) & (second < 0x80)) | lead_continuation
        out[tile, 0] = torch.where(valid, 0xFFFFFFFF, ascii_first)
        out[tile, 1] = valid.to(torch.int64)
        out[tile, 2] = torch.where(valid, 1 + ascii_first, 0)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(utf8_rows)(hold(codes.astype(np.int64), "cuda"))).astype(np.float64))
