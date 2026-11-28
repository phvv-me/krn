"""KernelBench level 1, the reductions over dimension 1 in eager PyTorch: `torch.mean`, `amax`, `amin`, `argmax` and
`argmin` with dim 1, on CUDA or MPS."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

OPS = {"mean": torch.mean, "max": torch.amax, "min": torch.amin, "argmax": torch.argmax, "argmin": torch.argmin}


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    data.check(bench(partial(OPS[data.params["op"]], dim=1))(torch.as_tensor(x, device=name)).cpu().numpy())
