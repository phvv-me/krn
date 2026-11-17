"""KernelBench level 1, problem 99 in eager PyTorch: `torch.nn.TripletMarginLoss` with margin 1, on CUDA or MPS."""

import pytest
import torch
from kbench import setup

LOSS = torch.nn.TripletMarginLoss(margin=1.0)


def triplet(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    return LOSS(anchor, positive, negative).reshape(1)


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
    anchor, positive, negative = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(triplet)(anchor, positive, negative).cpu().numpy())
