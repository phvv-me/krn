"""Correctness folder M2 (mbarrier phases) in Helion: each integer part doubled, then plus one, over 256-item tiles, the
1-D tile loop of examples/add.py (revision v1.6.0). Helion exposes no mbarrier or shared memory; each value stays in a
register, so no phase has anything to order, and the two steps stand in for the folder's two barrier phases. The
integer parts are taken on the host, as the krn version takes them. A fixed Config, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[256], num_warps=8))
def two_phases(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        doubled = x[tile] * 2
        out[tile] = doubled + 1
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (values,) = data.inputs
    x = hold(np.floor(values).astype(np.int32).reshape(-1), "cuda")
    data.check(to_numpy(bench(two_phases)(x)).astype(np.float64))
