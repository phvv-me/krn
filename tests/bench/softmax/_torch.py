"""Use fused PyTorch operations where available."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def normalized(x: torch.Tensor, *, by: str, then: str) -> torch.Tensor:
    if by == "exp" and then == "log":
        return torch.log_softmax(x, dim=-1)
    if by == "exp":
        result = torch.softmax(x, dim=-1, dtype=torch.float32)
    else:
        squares = x.float().square()
        result = squares / squares.sum(dim=-1, keepdim=True)
    if then != "identity":
        result = {"sqrt": torch.sqrt, "log": torch.log}[then](result)
    return result.to(x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch needs a CUDA or MPS device")
    (x,) = data.inputs
    data.check(to_numpy(bench(partial(normalized, **data.params))(Codec(name).hold(x))))
