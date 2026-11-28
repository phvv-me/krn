"""Correctness folder M1 (async copy pipeline) in eager PyTorch: each row's 8-column tiles summed, a view of each row as
tiles of 8 and torch.sum over the tiles, on CUDA or MPS. torch exposes no copy pipeline or stage count: its reduction
kernel stands in for the folder's staged tile loop. The integer parts are taken on the host, as the krn version takes
them."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def row_sums(a: torch.Tensor) -> torch.Tensor:
    return a.view(a.shape[0], -1, 8).sum(dim=1, dtype=torch.int32)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (values,) = data.inputs
    a = torch.as_tensor(np.floor(values).astype(np.int32), device=name)
    data.check(bench(row_sums)(a).cpu().numpy().reshape(-1).astype(np.float64))
