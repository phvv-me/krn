"""KernelBench level 1, the scans along rows in eager PyTorch, on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def cumprod_rows(x: torch.Tensor) -> torch.Tensor:
    return torch.cumprod(x, dim=1)


def cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x.flip(1), dim=1).flip(1)


def cumsum_exclusive(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((torch.zeros_like(x[:, :1]), torch.cumsum(x[:, :-1], dim=1)), dim=1)


def masked_cumsum(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x * (mask >= 0.5), dim=1)


VERSIONS = {
    "L1_090_cumprod": cumprod_rows,
    "L1_091_cumsum_reverse": cumsum_reverse,
    "L1_092_cumsum_exclusive": cumsum_exclusive,
    "L1_093_masked_cumsum": masked_cumsum,
}


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    held = (torch.as_tensor(v, device=name) for v in data.inputs)
    data.check(bench(VERSIONS[data.problem])(*held).cpu().numpy())
