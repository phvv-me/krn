"""KernelBench level 1, problem 37 in eager PyTorch: `torch.norm` with the Frobenius norm, on CUDA or MPS.
float16 and bfloat16 run in torch's own kernel; float8 decodes to float32 and encodes back."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def frobenius_normalize(codec: Codec, x: torch.Tensor) -> torch.Tensor:
    v = codec.decode(x)
    return codec.encode(v / torch.norm(v, p="fro"), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    codec = Codec(name)
    data.check(to_numpy(bench(partial(frobenius_normalize, codec))(codec.hold(x))))
