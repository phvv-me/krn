"""KernelBench level 1, problem 95 in eager PyTorch: `torch.nn.functional.cross_entropy` on the same labels,
on CUDA or MPS."""

import pytest
import torch
from kbench import setup


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    labels = torch.clamp(torch.floor(targets * logits.shape[1]).long(), max=logits.shape[1] - 1)
    return torch.nn.functional.cross_entropy(logits, labels).reshape(1)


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
    logits, targets = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(cross_entropy)(logits, targets).cpu().numpy())
