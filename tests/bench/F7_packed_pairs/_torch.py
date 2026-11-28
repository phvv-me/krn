"""Correctness folder F7 (packed pairs) in eager PyTorch: the two 16-bit lanes of each word of common.py, lane 0 lowest.
torch has no u16x2 or i16x2 type, so its narrowing cast stands in for the unpack: `.to(torch.int16)` of the word and of
the word shifted right by 16 keeps each lane's bits as two's complement, the unsigned reading masks them, and the lanes
are packed back into the word by shift and or, in int64 so every word stays exact; on CUDA or MPS."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def unpack(words: torch.Tensor) -> torch.Tensor:
    s0, s1 = words.to(torch.int16).long(), (words >> 16).to(torch.int16).long()
    u0, u1 = s0 & 0xFFFF, s1 & 0xFFFF
    return torch.stack([u0, u1, u1 << 16 | u0, s0, s1, (s1 & 0xFFFF) << 16 | (s0 & 0xFFFF)], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = hold((codes.astype(np.uint32) | (partners << 16)).view(np.int32), name)
    data.check(to_numpy(bench(unpack)(words)))
