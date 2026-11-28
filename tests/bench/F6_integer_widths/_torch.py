"""Correctness folder F6 in eager PyTorch: each byte's low 8, 4 and 2 bits read signed and unsigned. torch has no
arithmetic on its sub-byte dtypes (`torch.int4` and `torch.uint4` hold no elementwise kernels), so each width is the
plain idiom that stands in for a sub-byte element type: the low bits masked for the unsigned reading, and shifted to
the top of an int32 and arithmetically shifted back for the two's complement reading; on CUDA or MPS."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def widths(codes: torch.Tensor) -> torch.Tensor:
    x = codes.to(torch.int32)
    return torch.stack([(x << 24) >> 24, x, (x << 28) >> 28, x & 15, (x << 30) >> 30, x & 3], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(widths)(hold(codes, name))))
