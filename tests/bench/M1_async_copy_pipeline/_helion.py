"""Correctness folder M1 (async copy pipeline) in Helion: each tile of 8 rows sums its 8-column tiles, looping over
the tiles 16 at a time with the loop's pipeline depth set by the Config's range_num_stages (helion/runtime/config.py,
revision v1.6.0), which becomes the num_stages of the generated tl.range: Triton's software pipeline over the loop's
loads. The reduction loop of examples/sum.py over each row viewed as tiles of 8, accumulated in int64 (Helion's sum of
int32 is int64) and stored as int32. The integer parts are taken on the host, as the krn version takes them. A fixed
Config of three stages, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy


@helion.kernel(config=helion.Config(block_sizes=[8, 16], num_warps=4, range_num_stages=[0, 3]))
def row_sums(a: torch.Tensor) -> torch.Tensor:
    rows, tiles, width = a.size()
    out = torch.empty([rows, width], dtype=torch.int32, device=a.device)
    for tile_r in hl.tile(rows):
        acc = hl.zeros([tile_r, width], dtype=torch.int64)
        for tile_k in hl.tile(tiles):
            acc = acc + a[tile_r, tile_k, :].sum(dim=1)
        out[tile_r, :] = acc.to(torch.int32)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (values,) = data.inputs
    a = hold(np.floor(values).astype(np.int32).reshape(values.shape[0], -1, 8), "cuda")
    data.check(to_numpy(bench(row_sums)(a)).reshape(-1).astype(np.float64))
