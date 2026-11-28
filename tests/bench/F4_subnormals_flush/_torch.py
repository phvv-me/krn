"""Correctness folder F4 in eager PyTorch: every float32 subnormal of both signs, copied and multiplied by two (the
multiplier of the krn version, which a multiply by one would let a compiler fold away). torch keeps subnormals in
float32 arithmetic on CUDA and MPS, so every row is exact IEEE."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def scale(positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    return torch.stack([positive, positive * 2.0, negative, negative * 2.0], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    positive, negative = (hold(codes.view(np.float32), name) for codes in data.inputs)
    data.check(to_numpy(bench(scale)(positive, negative)))
