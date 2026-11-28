"""Correctness folder F2 in eager PyTorch: every float16 pattern widened to float32 by torch's cast, and its absolute
value and negation in float16 (`torch.abs`, unary minus); on CUDA or MPS."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def patterns(x: torch.Tensor) -> torch.Tensor:
    return torch.stack([x.float(), x.abs().float(), (-x).float()], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(patterns)(hold(codes.view(np.float16), name))))
