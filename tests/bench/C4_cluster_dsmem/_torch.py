"""Correctness folder C4 (cluster and distributed shared memory) in eager PyTorch: each block takes its partner block's
128 integer parts, the rows of each adjacent pair swapped by torch.flip, on CUDA or MPS. torch has no cluster launch or
distributed shared memory: the copy through global memory stands in for the exchange of tiles between the two blocks of
a cluster. The integer parts are taken on the host, as the krn version takes them."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device


def exchange(x: torch.Tensor) -> torch.Tensor:
    return x.view(-1, 2, x.shape[1]).flip(1).reshape(x.shape)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (values,) = data.inputs
    x = torch.as_tensor(np.floor(values).astype(np.int32), device=name)
    data.check(bench(exchange)(x).cpu().numpy().reshape(-1).astype(np.float64))
