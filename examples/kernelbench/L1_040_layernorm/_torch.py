"""KernelBench level 1, problem 40 in eager PyTorch: `F.layer_norm` over the three trailing axes, eps at torch's 1e-5
default, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, x.shape[1:])


def _best_device() -> str | None:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return None


@setup
def check(data, bench):
    if (name := _best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(layer_norm)(torch.as_tensor(x, device=name)).cpu().numpy())
