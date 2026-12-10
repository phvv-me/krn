"""GPU MODE problem 6 in eager PyTorch: `torch.nn.functional.conv1d` with one channel, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import best_device


def conv1d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.shape[0] < w.shape[0]:
        return x[:0]
    return F.conv1d(x.reshape(1, 1, -1), w.reshape(1, 1, -1)).reshape(-1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x, w = data.inputs
    data.check(bench(conv1d)(torch.as_tensor(x, device=name), torch.as_tensor(w, device=name)).cpu().numpy())
