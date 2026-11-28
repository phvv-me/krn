"""KernelBench level 1, problem 24 in eager PyTorch: `torch.log_softmax` along dimension 1, on CUDA or MPS.
float16 and bfloat16 run in torch's own kernel; float8 decodes to float32 and encodes back."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def log_softmax_rows(codec: Codec, x: torch.Tensor) -> torch.Tensor:
    v = codec.decode(x)
    return codec.encode(torch.log_softmax(v, dim=1), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    codec = Codec(name)
    data.check(to_numpy(bench(partial(log_softmax_rows, codec))(codec.hold(x))))
