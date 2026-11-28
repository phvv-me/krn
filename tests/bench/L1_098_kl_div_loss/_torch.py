"""KernelBench level 1, problem 98 in eager PyTorch: `torch.nn.functional.kl_div` with batchmean, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def kl_batchmean(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.kl_div(torch.log(predictions), targets, reduction="batchmean").reshape(1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    predictions, targets = (torch.as_tensor(x / x.sum(axis=1, keepdims=True), device=name) for x in data.inputs)
    data.check(bench(kl_batchmean)(predictions, targets).cpu().numpy())
