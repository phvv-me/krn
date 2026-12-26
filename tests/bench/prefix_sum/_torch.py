"""The running sum in eager PyTorch: `torch.cumsum` along dimension 1 or of a vector, on CUDA or MPS. The sums run in
float32 (`dtype=torch.float32`) for every input type, as the other languages' do: a bfloat16 cumsum rounds each partial
sum to bfloat16 and drifts far off on long rows. bfloat16 returns bfloat16; float8_e4m3fn decodes to float32
and returns float32. A vector's sums are stored back in its own type."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def cumsum_rows(codec: Codec, x: torch.Tensor) -> torch.Tensor:
    sums = codec.decode(x).cumsum(dim=1, dtype=torch.float32)
    return sums.to(torch.bfloat16) if x.dtype == torch.bfloat16 else sums


def prefix_sum(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x, dim=0, dtype=torch.float32).to(x.dtype)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Codec(name)
    (x,) = data.inputs
    data.check(to_numpy(bench(prefix_sum if x.ndim == 1 else partial(cumsum_rows, codec))(codec.hold(x))))
