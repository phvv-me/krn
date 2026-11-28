"""GPU MODE problem 7 in Helion: the transpose as a tiled copy, `hl.tile` over both axes and `.T` of each tile stored
at the transposed tile, the ragged edges masked by the compiler. Helion v1.6.0 has no transpose example; the kernel
shape follows examples/add.py (revision v1.6.0) with a 2-D tile. The tile is the fastest of 16 to 128 a side by 4 or
8 warps at 4096 by 4096 on the RTX 4090, ties within 1% going to the smaller tile, then to fewer warps."""

import helion
import helion.language as hl
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[16, 64], num_warps=4))
def transpose(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_n, tile_m] = x[tile_m, tile_n].T
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    data.check(to_numpy(bench(transpose)(hold(x, "cuda"))))
