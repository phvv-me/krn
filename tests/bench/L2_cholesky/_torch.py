import pytest
import torch
from kbench import setup
from kbench.tensors import best_device

from . import common


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    a = torch.as_tensor(common.matrix(*data.inputs), device=name)
    common.check(data, bench(torch.linalg.cholesky)(a).cpu().numpy())
