"""Correctness folder C2 (block hand-off) in eager PyTorch: the inclusive scan of each block's 256 integer parts by
torch.cumsum along the row, on CUDA or MPS. The library scan stands in for the folder's shared-memory Hillis-Steele
steps between block barriers; the integer parts are taken on the host, as the krn version takes them."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def scan_blocks(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x, dim=1, dtype=torch.int32)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (values,) = data.inputs
    x = torch.as_tensor(np.floor(values).astype(np.int32), device=name)
    data.check(bench(scan_blocks)(x).cpu().numpy().reshape(-1).astype(np.float64))
