"""Conversions in eager PyTorch by its dtype casts, on CUDA or MPS: every 16-bit pattern viewed as float16 and as
bfloat16 and widened to float32, and the float16 values narrowed to bfloat16 (round to nearest, ties to even), or held
as int16, narrowed to int8 (the low eight bits) and converted to float16. Each column leaves the device in its own type
and is widened on the host (exact), since Inductor drops a half cast that is widened again before a store
(`emulate_precision_casts` is off by default, torch 2.15)."""

import ml_dtypes
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def convert_floats(half: torch.Tensor, brain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return half.float(), half.to(torch.bfloat16), brain.float()


def convert_integers(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return codes.to(torch.int8), codes.to(torch.float16)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    if data.params["kind"] == "integers":
        columns = bench(convert_integers)(hold(codes.view(np.int16), name))
    else:
        columns = bench(convert_floats)(hold(codes.view(np.float16), name), hold(codes.view(ml_dtypes.bfloat16), name))
    data.check(np.stack([to_numpy(column).astype(np.float64) for column in columns], axis=1))
