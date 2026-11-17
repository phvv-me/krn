"""Cumulative sum along each row of a float32 batch with TileLang: one thread per row walks the row in order, with a
one-element fragment as the running sum. Metal has no tile scans, and the serial float32 prefix is the Metal-portable
form."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
SYNCHRONIZE = torch.mps.synchronize if DEVICE == "mps" else torch.cuda.synchronize


@tilelang.jit
def cumsum_kernel(a_x, b_y, rows: int, cols: int):
    a_x: T.Tensor((rows, cols), T.float32)
    b_y: T.Tensor((rows, cols), T.float32)
    with T.Kernel(rows, threads=1) as bx:
        run = T.alloc_fragment((1,), T.float32)
        run[0] = 0.0
        for c in T.serial(cols):
            run[0] = run[0] + a_x[bx, c]
            b_y[bx, c] = run[0]


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    cumsum_kernel(x, out, rows=x.shape[0], cols=x.shape[1])
    SYNCHRONIZE()
    return out


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(cumsum_rows)(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
