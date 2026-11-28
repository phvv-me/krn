"""Special function folder E2 in eager PyTorch: gamma, which torch lacks (torch.special has gammaln only), as
exp(lgamma(x)), the form torch's own functions compose to, on CUDA or MPS. Valid where gamma is positive, the folder's
range [0.5, 20]; exp turns lgamma's absolute error into a relative one, 7.3e-6 at 20, which the folder's band admits.
Every type composes in float32 and encodes back once: lgamma rounded to bfloat16 before the exponential is 8% off."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def gamma(codec: Codec, x: torch.Tensor) -> torch.Tensor:
    """Gamma of each element: exp(lgamma) in float32, returned in `x`'s shape and dtype."""
    return codec.encode(torch.lgamma(codec.decode(x).float()).exp(), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    codec = Codec(name)
    data.check(to_numpy(bench(partial(gamma, codec))(codec.hold(x))))
