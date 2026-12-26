"""The softmax of each row in eager PyTorch, on CUDA or MPS, through the fused operation where there is one. float16 and
bfloat16 run in torch's own kernel; float8 decodes to float32 and encodes back."""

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


def library(codec: Codec, x: torch.Tensor, *, function: str) -> torch.Tensor:
    return codec.encode(getattr(torch, function)(codec.decode(x), dim=1), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch needs a CUDA or MPS device")
    (x,) = data.inputs
    codec = Codec(name)
    call = partial(library, codec) if "function" in data.params else normalized
    data.check(to_numpy(bench(partial(call, **data.params))(codec.hold(x))))
