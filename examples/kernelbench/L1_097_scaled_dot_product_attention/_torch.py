"""KernelBench level 1, problem 97 in PyTorch: `scaled_dot_product_attention`, no mask or dropout, on CUDA or MPS."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v)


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
    q, k, v = (torch.as_tensor(x, device=name) for x in data.inputs)
    data.check(bench(attention)(q, k, v).cpu().numpy())
