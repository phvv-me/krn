"""GPU MODE problem 4 in eager PyTorch: the BT.601 luma as a matrix-vector product, on CUDA or MPS; the weight vector
is built on the device once, outside the timed call."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def grayscale(rgb: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return rgb @ weights


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (rgb,) = data.inputs
    weights = torch.tensor([0.299, 0.587, 0.114], device=name)
    data.check(bench(grayscale)(torch.as_tensor(rgb, device=name), weights).cpu().numpy())
