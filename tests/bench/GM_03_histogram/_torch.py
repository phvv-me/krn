"""GPU MODE problem 3 in eager PyTorch: `torch.bincount` with 256 bins, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def histogram(codes: torch.Tensor) -> torch.Tensor:
    return torch.bincount(codes.long(), minlength=256)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(bench(histogram)(torch.as_tensor(codes, device=name)).cpu().numpy())
