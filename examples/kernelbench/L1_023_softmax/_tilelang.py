"""Row softmax over rows of 393216 or 2500 columns in float32 with TileLang: one thread per row makes two passes over
its columns, an online maximum and scaled sum, then the normalizing write. Metal has no tile reductions, so no thread
team is used, and the column loop covers the whole row."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
SYNCHRONIZE = torch.mps.synchronize if DEVICE == "mps" else torch.cuda.synchronize


@tilelang.jit
def softmax_kernel(a_x, b_y, rows: int, cols: int):
    a_x: T.Tensor((rows, cols), T.float32)
    b_y: T.Tensor((rows, cols), T.float32)
    with T.Kernel(rows, threads=1) as bx:
        peak = T.alloc_fragment((1,), T.float32)
        total = T.alloc_fragment((1,), T.float32)
        peak[0] = -3.0e38
        total[0] = 0.0
        for c in T.serial(cols):
            v = a_x[bx, c]
            new_peak = T.max(peak[0], v)
            total[0] = total[0] * T.exp(peak[0] - new_peak) + T.exp(v - new_peak)
            peak[0] = new_peak
        for c in T.serial(cols):
            b_y[bx, c] = T.exp(a_x[bx, c] - peak[0]) / total[0]


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    softmax_kernel(x, out, rows=x.shape[0], cols=x.shape[1])
    SYNCHRONIZE()
    return out


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
