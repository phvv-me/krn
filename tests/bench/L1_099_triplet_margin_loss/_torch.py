"""KernelBench level 1, problem 99 in eager PyTorch: `torch.nn.TripletMarginLoss` with margin 1, on CUDA or MPS.
Every type computes in float32: the distances' square roots of sums taken in bfloat16 pass the type's tolerance."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy

LOSS = torch.nn.TripletMarginLoss(margin=1.0)


def triplet(codec: Codec, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    """The mean loss of three (batch, features) tensors in the codec's type, as float32 of shape (1,)."""
    anchor, positive, negative = (codec.decode(t).float() for t in (anchor, positive, negative))
    return LOSS(anchor, positive, negative).reshape(1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Codec(name)
    anchor, positive, negative = (codec.hold(x) for x in data.inputs)
    data.check(to_numpy(bench(partial(triplet, codec))(anchor, positive, negative)))
