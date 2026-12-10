"""The function folders E1 and E2 in eager PyTorch: each function's torch call, on CUDA or MPS.
The Bessel functions and normal CDF compute in float32. Float8 and float4 decode before the call."""

from functools import partial
from math import sqrt

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy

FUNCTIONS = {
    "acos": torch.acos,
    "asin": torch.asin,
    "atan": torch.atan,
    "cos": torch.cos,
    "cosh": torch.cosh,
    "erf": torch.erf,
    "exp": torch.exp,
    "exp2": torch.exp2,
    "expm1": torch.expm1,
    "floor": torch.floor,
    "log": torch.log,
    "log1p": torch.log1p,
    "log2": torch.log2,
    "sin": torch.sin,
    "sinh": torch.sinh,
    "sqrt": torch.sqrt,
    "tan": torch.tan,
    "digamma": torch.digamma,
    "erfc": torch.erfc,
    "erfinv": torch.erfinv,
    "expit": torch.sigmoid,
    "gamma": lambda v: torch.lgamma(v.float()).exp(),
    "gammaln": torch.lgamma,
    "i0": torch.i0,
    "i0e": torch.special.i0e,
    "i1": torch.special.i1,
    "j0": lambda x: torch.special.bessel_j0(x.float()),
    "j1": lambda x: torch.special.bessel_j1(x.float()),
    "ndtr": lambda x: 0.5 * torch.erfc(x.float() * (-1 / sqrt(2))),
}


def apply(codec: Codec, function: str, x: torch.Tensor) -> torch.Tensor:
    return codec.encode(FUNCTIONS[function](codec.decode(x)), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    codec = Codec(name)
    data.check(to_numpy(bench(partial(apply, codec, data.params["function"]))(codec.hold(x))))
