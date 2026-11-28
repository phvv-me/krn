"""KernelBench level 1, problem 95 in eager PyTorch: `torch.nn.functional.cross_entropy` on the same labels,
on CUDA or MPS.
float16 and bfloat16 run in torch's own kernel; float8 and float4 decode to float32."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def cross_entropy(codec: Codec, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits, targets = codec.decode(logits), codec.decode(targets)
    labels = torch.clamp(torch.floor(targets * logits.shape[1]).long(), max=logits.shape[1] - 1)
    return torch.nn.functional.cross_entropy(logits, labels).reshape(1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Codec(name)
    logits, targets = (codec.hold(x) for x in data.inputs)
    data.check(to_numpy(bench(partial(cross_entropy, codec))(logits, targets)))
