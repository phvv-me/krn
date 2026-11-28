"""Correctness folder F1 in eager PyTorch: every 16-bit pattern viewed as float16 and as bfloat16 and widened to float32
by torch's dtype casts, and the float16 values narrowed to bfloat16 by torch's cast (round to nearest, ties to even);
on CUDA or MPS. The narrowed column leaves the device as bfloat16 and is widened on the host (exact), since Inductor
drops a bfloat16 cast that is widened again before a store (`emulate_precision_casts` is off by default, torch 2.15)."""

import ml_dtypes
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def convert(half: torch.Tensor, brain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return half.float(), half.to(torch.bfloat16), brain.float()


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    half, brain = hold(codes.view(np.float16), name), hold(codes.view(ml_dtypes.bfloat16), name)
    data.check(np.stack([to_numpy(column).astype(np.float64) for column in bench(convert)(half, brain)], axis=1))
