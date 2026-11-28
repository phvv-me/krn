"""MinGPT's tanh GELU in float32 with TileLang: the elementwise form of problem 26 with the tanh expression, 256-lane
blocks along each row. The lowering guards the lanes past the row end itself, so a ragged dim needs no check in the
kernel."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

BLOCK = 256
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
SYNCHRONIZE = torch.mps.synchronize if DEVICE == "mps" else torch.cuda.synchronize


@tilelang.jit
def new_gelu_kernel(a_x, b_y, batch: int, dim: int, block: int = BLOCK):
    a_x: T.Tensor((batch, dim), T.float32)
    b_y: T.Tensor((batch, dim), T.float32)
    with T.Kernel(T.ceildiv(dim, block), batch, threads=block) as (bx, by):
        for i in T.Parallel(block):
            v = a_x[by, bx * block + i]
            b_y[by, bx * block + i] = 0.5 * v * (1.0 + T.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))


def new_gelu(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    new_gelu_kernel(x, out, batch=x.shape[0], dim=x.shape[1])
    SYNCHRONIZE()
    return out


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(new_gelu)(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
