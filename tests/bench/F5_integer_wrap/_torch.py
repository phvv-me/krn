"""Correctness folder F5 in eager PyTorch: each pattern's bytes as two int8 operands, and `+`, `-` and `*` on int8
tensors, which wrap in two's complement; on CUDA or MPS."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def wrap_ops(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack([a + b, a - b, a * b], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a, b = (hold(np.ascontiguousarray(pairs[:, byte]).view(np.int8), name) for byte in (1, 0))
    data.check(to_numpy(bench(wrap_ops)(a, b)))
