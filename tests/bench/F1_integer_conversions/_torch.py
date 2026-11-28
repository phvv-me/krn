"""Correctness folder F1 (integers) in eager PyTorch: each 16-bit pattern, held as int16, narrowed to int8 by torch's
cast (the low eight bits) and converted to float16 by torch's cast (round to nearest, ties to even); on CUDA or MPS.
Each column leaves the device in its own type, since Inductor drops a float16 cast that is widened again before a
store (`emulate_precision_casts` is off by default, torch 2.15)."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def convert(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return codes.to(torch.int8), codes.to(torch.float16)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    columns = bench(convert)(hold(codes.view(np.int16), name))
    data.check(np.stack([to_numpy(column).astype(np.float64) for column in columns], axis=1))
