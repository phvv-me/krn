"""Correctness folder M3 (bulk copy) in eager PyTorch: a direct copy of the integer parts by Tensor.clone, on CUDA or
MPS. torch exposes no bulk copy into shared memory: its device copy stands in for the folder's cp.async.bulk of each
block's tile. The integer parts are taken on the host, as the krn version takes them."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def copy(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (values,) = data.inputs
    x = torch.as_tensor(np.floor(values).astype(np.int32).reshape(-1), device=name)
    data.check(bench(copy)(x).cpu().numpy().astype(np.float64))
