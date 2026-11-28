"""Correctness folder F7 (packed quads) in eager PyTorch: the four 8-bit lanes of each word of common.py, lane 0 lowest.
torch has no u8x4 or i8x4 type, so its narrowing cast stands in for the unpack: `.to(torch.int8)` of the word shifted
right by 8k keeps lane k's bits as two's complement, the unsigned reading masks them, and the lanes are packed back into
the word by shift and sum, in int64 so every word stays exact; on CUDA or MPS."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def pack(lanes: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([(lane & 0xFF) << 8 * k for k, lane in enumerate(lanes)]).sum(dim=0)


def unpack(words: torch.Tensor) -> torch.Tensor:
    signed = [(words >> 8 * k).to(torch.int8).long() for k in range(4)]
    unsigned = [lane & 0xFF for lane in signed]
    return torch.stack([*unsigned, pack(unsigned), *signed, pack(signed)], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    words = hold((codes.astype(np.uint32) | ((codes ^ 0xFFFF).astype(np.uint32) << 16)).view(np.int32), name)
    data.check(to_numpy(bench(unpack)(words)))
