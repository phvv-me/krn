"""KernelBench level 1, problem 20 in eager PyTorch: Leaky ReLU, on CUDA or MPS.
float16 and bfloat16 run in torch's own kernel; float8 and float4 decode to float32 and encode back."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def leaky_relu(codec: Codec, x: torch.Tensor) -> torch.Tensor:
    return codec.encode(F.leaky_relu(codec.decode(x), negative_slope=0.01), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    codec = Codec(name)
    data.check(to_numpy(bench(partial(leaky_relu, codec))(codec.hold(x))))
