"""KernelBench level 1, problem 96 in eager PyTorch: `torch.nn.functional.smooth_l1_loss`, on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def huber(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.smooth_l1_loss(predictions, targets).reshape(1)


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
    predictions, targets = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(huber)(predictions, targets).cpu().numpy())
