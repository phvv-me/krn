"""KernelBench level 1, problem 49 in Helion: the maximum over dimension 1.

sum_kernel of Helion's examples/sum.py (revision v1.6.0) over the middle axis with amax in place of the sum, as in
L1_047: each program owns one batch row and a tile of 128 columns and folds dim1 in 64-row tiles into a running
maximum in the input's type that starts at -inf."""

import helion
import helion.language as hl
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1, 128, 64], num_warps=4))
def max_kernel(x: torch.Tensor) -> torch.Tensor:
    b, k, n = x.size()
    out = torch.empty([b, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        acc = hl.full([tile_b, tile_n], float("-inf"), dtype=x.dtype)
        for tile_k in hl.tile(k):
            acc = torch.maximum(acc, x[tile_b, tile_k, tile_n].amax(dim=1))
        out[tile_b, tile_n] = acc
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(max_kernel)(hold(x, "cuda"))))
