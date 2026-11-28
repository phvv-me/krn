"""Correctness folder U1 in eager PyTorch: the first invalid byte, validity and code-point count of every two-byte row,
from the closed form of Unicode's well-formed byte table (The Unicode Standard 16.0, Table 3-7) on whole tensors, on
CUDA or MPS. torch has no string decoder, so the table stands in for krn.data.strings: a row is valid when both bytes
are ASCII (two code points) or a lead byte C2 to DF meets a continuation byte 80 to BF (one); otherwise the first
invalid byte is the second when the first is ASCII, else the first."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

NONE = 0xFFFFFFFF


def utf8_rows(codes: torch.Tensor) -> torch.Tensor:
    first, second = codes >> 8, codes & 0xFF
    ascii_first = first < 0x80
    valid = (ascii_first & (second < 0x80)) | ((first >= 0xC2) & (first <= 0xDF) & (second >= 0x80) & (second <= 0xBF))
    bad = torch.where(valid, NONE, ascii_first.long())
    count = torch.where(valid, 1 + ascii_first.long(), 0)
    return torch.stack([bad, valid.long(), count], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(bench(utf8_rows)(torch.as_tensor(codes.astype(np.int64), device=name)).cpu().numpy().astype(np.float64))
