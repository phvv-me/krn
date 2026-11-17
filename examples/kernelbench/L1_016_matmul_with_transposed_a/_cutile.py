"""KernelBench level 1, problem 16 in cuTile: C = A.T @ B in float32 with A stored as (K, M).
One 32 by 32 tile of C per block. Each tile of A is loaded in its storage order and permuted in registers,
so the transpose costs no copy; the mma is exact float32, with no tfloat32 cast."""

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
    for k in range(ct.num_tiles(a, axis=0, shape=(tk, tm))):
        x = ct.permute(ct.load(a, index=(k, bm), shape=(tk, tm), padding_mode=ct.PaddingMode.ZERO), (1, 0))
        y = ct.load(b, index=(k, bn), shape=(tk, tn), padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(x, y, acc)
    ct.store(c, index=(bm, bn), tile=acc)


def transposed_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = torch.empty(a.shape[1], b.shape[1], dtype=a.dtype, device=a.device)
    grid = ((a.shape[1] + TM - 1) // TM, (b.shape[1] + TN - 1) // TN)
    ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, (a, b, c, TM, TN, TK))
    torch.cuda.synchronize()
    return c


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    a, b = data.inputs
    data.check(
        bench(transposed_matmul)(torch.as_tensor(a, device="cuda"), torch.as_tensor(b, device="cuda")).cpu().numpy()
    )
