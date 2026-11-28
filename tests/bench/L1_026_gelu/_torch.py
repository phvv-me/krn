"""KernelBench level 1, problem 26 in eager PyTorch: `F.gelu`, the exact erf form, on CUDA or MPS. bfloat16 runs in
torch's own kernel; float8_e4m3fn and float4_e2m1fn decode to float32, compute, and encode back to their own type."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def gelu(codec: Codec, x: torch.Tensor) -> torch.Tensor:
    return codec.encode(F.gelu(codec.decode(x)), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Codec(name)
    (x,) = data.inputs
    data.check(to_numpy(bench(partial(gelu, codec))(codec.hold(x))))
