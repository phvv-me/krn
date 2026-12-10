"""PyTorch floors the floating input and sums its eight-column tiles on the device."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold


def row_sums(a: torch.Tensor) -> torch.Tensor:
    return a.floor().view(a.shape[0], -1, 8).sum(dim=1, dtype=torch.int32)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (values,) = data.inputs
    a = hold(values, name)
    data.check(bench(row_sums)(a).cpu().numpy().reshape(-1).astype(np.float64))
