"""KernelBench level 1, problem 33 in PyTorch: training-mode `batch_norm`, unit scale and zero shift, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device


def batch_norm(x: torch.Tensor) -> torch.Tensor:
    return F.batch_norm(x, None, None, training=True, eps=1e-5)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(batch_norm)(torch.as_tensor(x, device=name)).cpu().numpy())
