"""KernelBench level 1, problem 94 in eager PyTorch: `torch.mean` of the squared differences, on CUDA or MPS.
float16 and bfloat16 run in torch's own kernel; float8 and float4 decode to float32."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def mse(codec: Codec, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions, targets = codec.decode(predictions), codec.decode(targets)
    return torch.mean((predictions - targets) ** 2).reshape(1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Codec(name)
    predictions, targets = (codec.hold(x) for x in data.inputs)
    data.check(to_numpy(bench(partial(mse, codec))(predictions, targets)))
