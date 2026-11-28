"""KernelBench level 1, problem 51 in Helion: the index of the maximum over dimension 1, the first index on a tie.

sum_kernel of Helion's examples/sum.py (revision v1.6.0) over the middle axis with torch.argmax in place of the sum:
each program owns one batch row and a tile of 128 columns, and Helion lowers the argmax over the whole of dim1 to a
loop of 16-row steps carrying a (maximum, first index) pair per column."""

import helion
import helion.language as hl
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[1, 128], reduction_loops=[16], num_warps=4))
def argmax_kernel(x: torch.Tensor) -> torch.Tensor:
    b, _, n = x.size()
    out = torch.empty([b, n], dtype=torch.int64, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        out[tile_b, tile_n] = torch.argmax(x[tile_b, :, tile_n], dim=1)
    return out


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(argmax_kernel)(hold(x, "cuda"))))
