"""Correctness folder M2 (mbarrier phases) in eager PyTorch: each integer part doubled, then plus one, on CUDA or MPS.
torch has no mbarrier: its two elementwise kernels run in stream order, which stands in for the two phases of the
folder's barrier. The integer parts are taken on the host, as the krn version takes them."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def two_phases(x: torch.Tensor) -> torch.Tensor:
    return x * 2 + 1


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (values,) = data.inputs
    x = torch.as_tensor(np.floor(values).astype(np.int32).reshape(-1), device=name)
    data.check(bench(two_phases)(x).cpu().numpy().astype(np.float64))
