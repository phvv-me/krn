"""Correctness folder C3 (grid sync) in eager PyTorch: every item stores its integer part plus one, then each position
sums what every block stored there, tiled over the blocks, on CUDA or MPS. torch has no grid barrier: its kernel
boundary between the add and the column sum orders the stores before any read.
The integer inputs are prepared on the host."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

from tests.bench.C3_grid_sync.common import padded_words

THREADS = 256


def grid_sum(x: torch.Tensor) -> torch.Tensor:
    stored = (x + 1).view(-1, THREADS)
    return stored.sum(dim=0, dtype=torch.int32).repeat(stored.shape[0])


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (values,) = data.inputs
    x = torch.as_tensor(padded_words(values), device=name)
    data.check(bench(grid_sum)(x).cpu().numpy().astype(np.float64)[: values.size])
