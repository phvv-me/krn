"""Sum over the middle axis of a float32 (batch, dim1, dim2) tensor, kept as an axis of length one, with TileLang: a
block of 256 columns walks dim1 serially, each lane holding one column's float32 partial sum, and the compiler guards
the ragged column tail."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

BLOCK = 256
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
SYNCHRONIZE = torch.mps.synchronize if DEVICE == "mps" else torch.cuda.synchronize


@tilelang.jit
def sum_dim1_kernel(a_x, b_y, batch: int, dim1: int, dim2: int, block: int = BLOCK):
    a_x: T.Tensor((batch, dim1, dim2), T.float32)
    b_y: T.Tensor((batch, dim2), T.float32)
    with T.Kernel(T.ceildiv(dim2, block), batch, threads=block) as (bx, by):
        acc = T.alloc_fragment((block,), T.float32)
        T.clear(acc)
        for k in T.serial(dim1):
            for i in T.Parallel(block):
                acc[i] = acc[i] + a_x[by, k, bx * block + i]
        for i in T.Parallel(block):
            b_y[by, bx * block + i] = acc[i]


def sum_over_dim1(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape[0], x.shape[2], dtype=torch.float32, device=x.device)
    sum_dim1_kernel(x, out, batch=x.shape[0], dim1=x.shape[1], dim2=x.shape[2])
    SYNCHRONIZE()
    return out.unsqueeze(1)


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(sum_over_dim1)(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
