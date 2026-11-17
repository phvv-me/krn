"""LayerNorm over the three trailing axes of a float32 batch, eps 1e-5, with TileLang: one thread per sample walks
its values in 1024-element chunks in three passes (mean, centered sum of squares, normalize). The chunk sums keep
float32 accumulation within the tolerance, and one thread per sample is the Metal-portable form."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

CHUNK = 1024
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
SYNCHRONIZE = torch.mps.synchronize if DEVICE == "mps" else torch.cuda.synchronize


@tilelang.jit
def layer_norm_kernel(a_x, b_y, batch: int, n: int, chunk: int = CHUNK):
    a_x: T.Tensor((batch, n), T.float32)
    b_y: T.Tensor((batch, n), T.float32)
    with T.Kernel(batch, threads=1) as bx:
        part = T.alloc_fragment((1,), T.float32)
        total = T.alloc_fragment((1,), T.float32)
        mean = T.alloc_fragment((1,), T.float32)
        rstd = T.alloc_fragment((1,), T.float32)
        total[0] = 0.0
        for c in T.serial(T.ceildiv(n, chunk)):
            part[0] = 0.0
            for j in T.serial(T.min(chunk, n - c * chunk)):
                part[0] = part[0] + a_x[bx, c * chunk + j]
            total[0] = total[0] + part[0]
        mean[0] = total[0] / n
        total[0] = 0.0
        for c in T.serial(T.ceildiv(n, chunk)):
            part[0] = 0.0
            for j in T.serial(T.min(chunk, n - c * chunk)):
                d = a_x[bx, c * chunk + j] - mean[0]
                part[0] = part[0] + d * d
            total[0] = total[0] + part[0]
        rstd[0] = 1.0 / T.sqrt(total[0] / n + 1e-5)
        for c in T.serial(T.ceildiv(n, chunk)):
            for j in T.serial(T.min(chunk, n - c * chunk)):
                b_y[bx, c * chunk + j] = (a_x[bx, c * chunk + j] - mean[0]) * rstd[0]


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(x.shape[0], -1)
    out = torch.empty_like(flat)
    layer_norm_kernel(flat, out, batch=flat.shape[0], n=flat.shape[1])
    SYNCHRONIZE()
    return out.view(x.shape)


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(layer_norm)(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
