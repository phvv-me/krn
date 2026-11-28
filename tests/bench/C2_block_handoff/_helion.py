"""Correctness folder C2 (block hand-off) in Helion: each block's 256 integer parts scanned by torch.cumsum along the
row (lowered to hl.cumsum, helion/language/scan_ops.py, revision v1.6.0), one tile of rows at a time with the whole row
in the tile, the row loop of examples/softmax.py. Helion exposes no shared memory or block barrier; the scan it lowers
to Triton's hands the warp totals over through shared memory, which stands in for the folder's Hillis-Steele steps.
The integer parts are taken on the host, as the krn version takes them. A fixed Config, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1], num_warps=8))
def scan_blocks(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.cumsum(x[tile, :], dim=1)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (values,) = data.inputs
    x = hold(np.floor(values).astype(np.int32), "cuda")
    data.check(to_numpy(bench(scan_blocks)(x)).reshape(-1).astype(np.float64))
