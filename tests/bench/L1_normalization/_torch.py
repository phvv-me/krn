"""KernelBench level 1, the normalizations in eager PyTorch: torch's own function of each kind, on CUDA or MPS.
float16 and bfloat16 run in torch's own kernel; float8 decodes to float32 and encodes back."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy

KINDS = {
    "batch": lambda v: F.batch_norm(v, None, None, training=True, eps=1e-5),
    "instance": lambda v: F.instance_norm(v, eps=1e-5),
    "group": lambda v: F.group_norm(v, 8, eps=1e-5),
    "rms": lambda v: v / torch.sqrt(torch.mean(v * v, dim=1, keepdim=True) + 1e-5),
    "frobenius": lambda v: v / torch.norm(v, p="fro"),
    "l1": lambda v: v / torch.mean(torch.abs(v), dim=1, keepdim=True),
    "l2": lambda v: v / torch.norm(v, p=2, dim=1, keepdim=True),
    "layer": lambda v: F.layer_norm(v, v.shape[1:]),
}


def normalize(codec: Codec, kind: str, x: torch.Tensor) -> torch.Tensor:
    return codec.encode(KINDS[kind](codec.decode(x)), x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (x,) = data.inputs
    codec = Codec(name)
    data.check(to_numpy(bench(partial(normalize, codec, data.params["kind"]))(codec.hold(x))))
