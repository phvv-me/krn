"""C = A @ B and C = A.T @ B in cuTile in float32, one 32 by 32 tile of C per block. The tiles of A and B are loaded
with zero padding and accumulated with an exact float32 mma, the float32 tile matmul of the cuTile samples without the
tfloat32 cast; a tile of A stored as (K, M) is permuted in registers, so the transpose costs no copy."""

from functools import partial

import cuda.tile as ct
import pytest
import torch
from kbench import setup

TM, TN, TK = 32, 32, 32


@ct.kernel
def matmul_kernel(
    a, b, c, tm: ct.Constant[int], tn: ct.Constant[int], tk: ct.Constant[int], transposed: ct.Constant[bool]
):
    bm = ct.bid(0)
    bn = ct.bid(1)
    acc = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(ct.num_tiles(b, axis=0, shape=(tk, tn))):
        if transposed:
            x = ct.permute(ct.load(a, index=(k, bm), shape=(tk, tm), padding_mode=ct.PaddingMode.ZERO), (1, 0))
        else:
            x = ct.load(a, index=(bm, k), shape=(tm, tk), padding_mode=ct.PaddingMode.ZERO)
        y = ct.load(b, index=(k, bn), shape=(tk, tn), padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(x, y, acc)
    ct.store(c, index=(bm, bn), tile=acc)


def matmul(a: torch.Tensor, b: torch.Tensor, transposed: bool) -> torch.Tensor:
    c = torch.empty(a.shape[1 if transposed else 0], b.shape[1], dtype=a.dtype, device=a.device)
    grid = ((c.shape[0] + TM - 1) // TM, (c.shape[1] + TN - 1) // TN)
    ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, (a, b, c, TM, TN, TK, transposed))
    return c


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuTile needs a CUDA device here")
    a, b = (torch.as_tensor(x, device="cuda") for x in data.inputs)
    data.check(bench(partial(matmul, **data.params))(a, b).cpu().numpy())
