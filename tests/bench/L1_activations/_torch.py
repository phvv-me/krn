"""KernelBench level 1, the activations in eager PyTorch: each function's torch call, on CUDA or MPS.
float16 and bfloat16 run in torch's own kernel; float8 decodes to float32 and encodes back."""

import math
from functools import partial

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy

FUNCTIONS = {
    "relu": torch.relu,
    "leaky_relu": partial(F.leaky_relu, negative_slope=0.01),
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "swish": lambda v: v * torch.sigmoid(v),
    "selu": torch.selu,
    "hard_sigmoid": F.hardsigmoid,
    "softplus": F.softplus,
    "softsign": lambda v: v / (1 + torch.abs(v)),
    "elu": partial(F.elu, alpha=1.0),
    "hardtanh": partial(F.hardtanh, min_val=-1.0, max_val=1.0),
    "gelu": F.gelu,
    "new_gelu": lambda v: 0.5 * v * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * torch.pow(v, 3.0)))),
}


def activation(codec: Codec, function: str, x: torch.Tensor) -> torch.Tensor:
    return codec.encode(FUNCTIONS[function](codec.decode(x)), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    codec = Codec(name)
    data.check(to_numpy(bench(partial(activation, codec, data.params["function"]))(codec.hold(x))))
