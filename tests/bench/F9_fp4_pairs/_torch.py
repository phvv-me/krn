"""Correctness folder F9 (fp4 pairs) in eager PyTorch: each byte's two E2M1 codes, low nibble first, decoded by a lookup
in the table of the 16 E2M1 values that `kbench.tensors.Codec` holds (code 8 is -0.0). torch's float4_e2m1fn_x2 dtype
holds packed bytes but has no cast to float32, so the table lookup stands in for the decode; on CUDA or MPS."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, hold, to_numpy


def decode_pairs(codec: Codec, codes: torch.Tensor) -> torch.Tensor:
    return torch.stack([codec.decode(codes & 15), codec.decode(codes >> 4)], dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Codec(name)
    (codes,) = data.inputs
    data.check(to_numpy(bench(partial(decode_pairs, codec))(hold(codes, name))))
