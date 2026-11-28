"""Correctness folder A1 in eager PyTorch: the histogram of the low bytes by torch.bincount, torch's histogram call
(atomic adds into the bins on CUDA), on CUDA or MPS. One count fills the u32, float16 and bfloat16 bins, since every
count (256) is exact in each."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, to_numpy


def histogram(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    counts = torch.bincount(codes.int() & 0xFF, minlength=256)
    return counts.to(torch.uint32), counts.half(), counts.bfloat16()


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    bins = bench(histogram)(torch.as_tensor(codes, device=name))
    data.check(np.stack([to_numpy(column).astype(np.float64) for column in bins], axis=1))
