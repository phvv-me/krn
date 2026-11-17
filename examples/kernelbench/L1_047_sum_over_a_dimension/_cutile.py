"""KernelBench level 1, problem 47 in cuTile: the sum over dimension 1 kept as an axis of length one.
A block owns one batch row and TJ columns of the output and streams the reduced axis through TK-row tiles,
accumulating per lane and reducing the lanes at the end. The ragged tiles are zero padded."""

import cuda.tile as ct
import pytest
import torch
from kbench import setup

TK, TJ = 64, 128


@ct.kernel
def sum_kernel(x, y, tk: ct.Constant[int], tj: ct.Constant[int]):
    b = ct.bid(0)
    j = ct.bid(1)
    acc = ct.zeros((1, tk, tj), dtype=ct.float32)
    for k in range(ct.num_tiles(x, axis=1, shape=(1, tk, tj))):
        acc += ct.load(x, index=(b, k, j), shape=(1, tk, tj), padding_mode=ct.PaddingMode.ZERO)
    ct.store(y, index=(b, 0, j), tile=ct.sum(acc, axis=1, keepdims=True))


def sum_over_dim1(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty(x.shape[0], 1, x.shape[2], dtype=x.dtype, device=x.device)
    grid = (x.shape[0], (x.shape[2] + TJ - 1) // TJ)
    ct.launch(torch.cuda.current_stream(), grid, sum_kernel, (x, y, TK, TJ))
    torch.cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(sum_over_dim1)(torch.as_tensor(x, device="cuda")).cpu().numpy())
