"""KernelBench level 1, problem 1 in cuTile: C = A @ B in float32, one 32 by 32 tile of C per block.
The tiles of A and B are loaded with zero padding and accumulated with an exact float32 mma, the float32
tile matmul of the cuTile samples without the tfloat32 cast."""

import cuda.tile as ct
import pytest
import torch
from kbench import setup

TM, TN, TK = 32, 32, 32


@ct.kernel
def matmul_kernel(a, b, c, tm: ct.Constant[int], tn: ct.Constant[int], tk: ct.Constant[int]):
    bm = ct.bid(0)
    bn = ct.bid(1)
    acc = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(ct.num_tiles(a, axis=1, shape=(tm, tk))):
        x = ct.load(a, index=(bm, k), shape=(tm, tk), padding_mode=ct.PaddingMode.ZERO)
        y = ct.load(b, index=(k, bn), shape=(tk, tn), padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(x, y, acc)
    ct.store(c, index=(bm, bn), tile=acc)


def square_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = torch.empty(a.shape[0], b.shape[1], dtype=a.dtype, device=a.device)
    grid = ((a.shape[0] + TM - 1) // TM, (b.shape[1] + TN - 1) // TN)
    ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, (a, b, c, TM, TN, TK))
    torch.cuda.synchronize()
    return c


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    a, b = data.inputs
    data.check(bench(square_matmul)(torch.as_tensor(a, device="cuda"), torch.as_tensor(b, device="cuda")).cpu().numpy())
